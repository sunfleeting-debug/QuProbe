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

# === Segment 1 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.circuits import qasm_output
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)

def _pauli_pow_matrix(pauli, exponent):
    phase = np.exp(1j * np.pi * exponent)
    return 0.5 * ((1 + phase) * _I + (1 - phase) * pauli)

def _phased_xz_matrix(x_exponent, z_exponent, axis_phase_exponent):
    return _pauli_pow_matrix(_Z, axis_phase_exponent + z_exponent) @ _pauli_pow_matrix(_X, x_exponent) @ _pauli_pow_matrix(_Z, -axis_phase_exponent)

def _random_density_matrix(seed=42):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    positive = matrix @ matrix.conj().T
    return positive / np.trace(positive)

@pytest.mark.parametrize('x_exponent', [0.5, 1.5, 0.37])
def test_qsc_r1_unitary_matches_first_principles_matrix_for_all_numeric_branches_s1_1(x_exponent):
    z_exponent = 0.41
    axis_phase_exponent = -0.23
    gate = PhasedXZGate(x_exponent=x_exponent, z_exponent=z_exponent, axis_phase_exponent=axis_phase_exponent)
    expected = _phased_xz_matrix(x_exponent, z_exponent, axis_phase_exponent)
    actual = cirq.unitary(gate)
    assert cirq.num_qubits(gate) == 1
    assert cirq.qid_shape(gate) == (2,)
    assert cirq.has_unitary(gate)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, _I, rtol=1e-12, atol=1e-12)
    assert abs(actual[0, 1].imag) > 0.001
    assert np.linalg.norm(actual - actual.T) > 0.001

def test_qsc_r1_decomposition_has_exact_gates_and_unitary_s1_2():
    q = cirq.LineQubit(0)
    x, z, a = (0.37, 0.41, -0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    decomposition = tuple(cirq.decompose_once(gate.on(q)))
    expected_operations = (cirq.Z(q) ** (-a), cirq.X(q) ** x, cirq.Z(q) ** (a + z))
    assert decomposition == expected_operations
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(decomposition)), _phased_xz_matrix(x, z, a), rtol=1e-12, atol=1e-12)

def test_qsc_r1_from_zyz_exponents_and_angles_match_first_principles_zyz_s1_3():
    z0, y, z1 = (0.27, 0.43, -0.31)
    expected = _pauli_pow_matrix(_Z, z1) @ _pauli_pow_matrix(_Y, y) @ _pauli_pow_matrix(_Z, z0)
    from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    from_angles = PhasedXZGate.from_zyz_angles(z0_rad=np.pi * z0, y_rad=np.pi * y, z1_rad=np.pi * z1)
    np.testing.assert_allclose([from_exponents.x_exponent, from_exponents.z_exponent, from_exponents.axis_phase_exponent], [y, z0 + z1, -z0 + 0.5], rtol=0, atol=1e-15)
    np.testing.assert_allclose(cirq.unitary(from_exponents), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(from_angles), expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_from_generic_complex_matrix_preserves_channel_and_pauli_transfer_s1_4():
    rng = np.random.default_rng(42)
    ginibre = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q_matrix, r_matrix = np.linalg.qr(ginibre)
    diagonal_phases = np.diag(r_matrix) / np.abs(np.diag(r_matrix))
    reference = q_matrix * diagonal_phases
    assert np.linalg.norm(reference - reference.conj().T) > 0.01
    assert np.linalg.norm(reference - reference.T) > 0.01
    assert np.max(np.abs(reference.imag)) > 0.01
    recovered_gate = PhasedXZGate.from_matrix(reference)
    recovered = cirq.unitary(recovered_gate)
    overlap = abs(np.trace(reference.conj().T @ recovered)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-10)
    rho = _random_density_matrix(seed=42)
    np.testing.assert_allclose(recovered @ rho @ recovered.conj().T, reference @ rho @ reference.conj().T, rtol=1e-10, atol=1e-10)
    paulis = (_I, _X, _Y, _Z)
    reference_transfer = np.array([[np.real(np.trace(reference.conj().T @ left @ reference @ right)) / 2 for right in paulis] for left in paulis])
    recovered_transfer = np.array([[np.real(np.trace(recovered.conj().T @ left @ recovered @ right)) / 2 for right in paulis] for left in paulis])
    np.testing.assert_allclose(recovered_transfer, reference_transfer, rtol=1e-10, atol=1e-10)

def test_qsc_r1_canonicalization_exercises_all_numeric_branches_s1_5():
    cases = [((-0.5, 2.4, -0.7), (0.5, 0.4, 0.3)), ((3.5, -0.6, 0.3), (0.5, -0.6, -0.7)), ((2.0, 1.4, 0.9), (0.0, -0.6, 0.0)), ((1.0, 0.6, 0.8), (1.0, 0.0, -0.9))]
    rho = _random_density_matrix(seed=43)
    for (x, z, a), expected_parameters in cases:
        original = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        canonical = original._canonical()
        np.testing.assert_allclose([canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent], expected_parameters, rtol=0, atol=1e-12)
        assert original == canonical
        original_unitary = cirq.unitary(original)
        canonical_unitary = cirq.unitary(canonical)
        overlap = abs(np.trace(original_unitary.conj().T @ canonical_unitary)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(original_unitary @ rho @ original_unitary.conj().T, canonical_unitary @ rho @ canonical_unitary.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_canonical_helper_and_clifford_lookup_table_are_exact_s1_6():
    helper_cases = [((-0.5, 2.5, -0.25), (0.5, 0.5, 0.75)), ((3.5, -0.5, 0.25), (0.5, 1.5, 1.25)), ((0.0, -0.5, 1.7), (0.0, 1.5, 0.0)), ((1.0, 0.5, 0.2), (1.0, 0.0, 0.45))]
    for arguments, expected in helper_cases:
        np.testing.assert_allclose(_canonical_xza_mod_2(*arguments), expected, rtol=0, atol=1e-15)
    expected_cliffords = frozenset({(0.0, z, 0.0) for z in (0.0, 0.5, 1.0, 1.5)} | {(0.5, z, a) for z in (0.0, 0.5, 1.0, 1.5) for a in (0.0, 0.5, 1.0, 1.5)} | {(1.0, 0.0, a) for a in np.arange(0.0, 2.0, 0.25)})
    actual_cliffords = _clifford_as_phasedzx_params()
    assert actual_cliffords == expected_cliffords
    assert len(actual_cliffords) == 28
    exact = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=1.0)
    assert cirq.has_stabilizer_effect(exact)
    assert exact.canonical_clifford() is exact
    close = PhasedXZGate(x_exponent=0.500000005, z_exponent=0.499999995, axis_phase_exponent=1.000000005)
    snapped = close.canonical_clifford()
    assert cirq.has_stabilizer_effect(close)
    assert snapped == exact
    assert snapped.x_exponent == 0.5
    assert snapped.z_exponent == 0.5
    assert snapped.axis_phase_exponent == 1.0
    non_clifford = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=-0.23)
    assert not cirq.has_stabilizer_effect(non_clifford)
    assert non_clifford.canonical_clifford() is None

def test_qsc_r1_parameterization_resolution_and_with_z_exponent_s1_7():
    x_symbol, z_symbol, a_symbol = sympy.symbols('x z a')
    parameterized = PhasedXZGate(x_exponent=x_symbol, z_exponent=z_symbol, axis_phase_exponent=a_symbol)
    assert cirq.is_parameterized(parameterized)
    assert cirq.parameter_names(parameterized) == {'x', 'z', 'a'}
    assert not cirq.has_unitary(parameterized)
    assert cirq.unitary(parameterized, default=None) is None
    assert parameterized._pauli_expansion_() is NotImplemented
    assert not cirq.has_stabilizer_effect(parameterized)
    resolved = cirq.resolve_parameters(parameterized, {'x': 0.37, 'z': 0.41, 'a': -0.23}, recursive=True)
    assert not cirq.is_parameterized(resolved)
    np.testing.assert_allclose(cirq.unitary(resolved), _phased_xz_matrix(0.37, 0.41, -0.23), rtol=1e-12, atol=1e-12)
    replacement_symbol = sympy.Symbol('replacement_z')
    replaced = resolved.with_z_exponent(replacement_symbol)
    assert replaced.x_exponent == resolved.x_exponent
    assert replaced.axis_phase_exponent == resolved.axis_phase_exponent
    assert replaced.z_exponent == replacement_symbol
    assert cirq.parameter_names(replaced) == {'replacement_z'}

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_qsc_r1_parameter_resolution_rejects_each_complex_exponent_s1_8(field):
    symbol = sympy.Symbol('bad')
    parameters = {'x_exponent': 0.37, 'z_exponent': 0.41, 'axis_phase_exponent': -0.23}
    parameters[field] = symbol
    gate = PhasedXZGate(**parameters)
    with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
        cirq.resolve_parameters(gate, {'bad': 0.2 + 0.3j})

def test_qsc_r1_inverse_is_nontrivial_exact_adjoint_and_round_trips_density_matrix_s1_9():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=-0.23)
    inverse = cirq.inverse(gate)
    assert inverse is not gate
    np.testing.assert_allclose([inverse.x_exponent, inverse.z_exponent, inverse.axis_phase_exponent], [-0.37, -0.41, 0.18], rtol=0, atol=1e-15)
    unitary = cirq.unitary(gate)
    inverse_unitary = cirq.unitary(inverse)
    assert np.linalg.norm(inverse_unitary - unitary) > 0.1
    np.testing.assert_allclose(inverse_unitary, unitary.conj().T, rtol=1e-12, atol=1e-12)
    rho = _random_density_matrix(seed=44)
    evolved = unitary @ rho @ unitary.conj().T
    recovered = inverse_unitary @ evolved @ inverse_unitary.conj().T
    np.testing.assert_allclose(recovered, rho, rtol=1e-12, atol=1e-12)
    assert gate.__pow__(1) is gate
    assert gate.__pow__(2) is NotImplemented

def test_qsc_r1_phase_by_changes_axis_and_has_exact_phase_sensitive_action_s1_10():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=-0.23)
    phase_turns = 0.17
    phased = cirq.phase_by(gate, phase_turns, 0)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent
    np.testing.assert_allclose(phased.axis_phase_exponent, -0.23 + 2 * phase_turns, rtol=0, atol=1e-15)
    expected = _phased_xz_matrix(0.37, 0.41, -0.23 + 2 * phase_turns)
    actual = cirq.unitary(phased)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(actual - cirq.unitary(gate)) > 0.1
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(actual @ psi, expected @ psi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_qasm_diagram_repr_and_json_preserve_all_parameters_s1_11():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=-0.23)
    expected_text = 'PhXZ(a=-0.23,x=0.37,z=0.41)'
    expected_repr = 'cirq.PhasedXZGate(axis_phase_exponent=-0.23, x_exponent=0.37, z_exponent=0.41)'
    assert str(gate) == expected_text
    assert cirq.circuit_diagram_info(gate).wire_symbols == (expected_text,)
    assert repr(gate) == expected_repr
    reconstructed = eval(repr(gate), {'cirq': cirq})
    assert reconstructed == gate
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    assert gate._json_dict_() == {'axis_phase_exponent': -0.23, 'x_exponent': 0.37, 'z_exponent': 0.41}
    restored = cirq.read_json(json_text=cirq.to_json(gate))
    assert restored == gate
    np.testing.assert_allclose(cirq.unitary(restored), cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    q = cirq.LineQubit(0)
    qasm_args = cirq.QasmArgs(precision=10, version='2.0', qubit_id_map={q: 'q[0]'}, meas_key_id_map={})
    expected_qasm_gate = qasm_output.QasmUGate(lmda=0.73, theta=0.37, phi=-0.32)
    actual_qasm = cirq.qasm(gate, args=qasm_args, qubits=(q,))
    expected_qasm = cirq.qasm(expected_qasm_gate, args=qasm_args, qubits=(q,))
    assert actual_qasm == expected_qasm
    assert 'q[0]' in actual_qasm
    expected_qasm_unitary = cirq.unitary(expected_qasm_gate)
    gate_unitary = cirq.unitary(gate)
    overlap = abs(np.trace(expected_qasm_unitary.conj().T @ gate_unitary)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-12, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.circuits import qasm_output
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)

def _pauli_pow_matrix_s2(pauli, exponent):
    phase = np.exp(1j * np.pi * exponent)
    return 0.5 * ((1 + phase) * _I + (1 - phase) * pauli)

def _phased_xz_matrix_s2(x_exponent, z_exponent, axis_phase_exponent):
    return _pauli_pow_matrix_s2(_Z, axis_phase_exponent + z_exponent) @ _pauli_pow_matrix_s2(_X, x_exponent) @ _pauli_pow_matrix_s2(_Z, -axis_phase_exponent)

def _random_density_matrix_s2(seed=42):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    positive = matrix @ matrix.conj().T
    return positive / np.trace(positive)

def test_qsc_r1_pauli_expansion_reads_every_key_and_reconstructs_exact_action_s2_1():
    x, z, a = (0.37, 0.41, -0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    expected_coefficients = {'I': phase * np.cos(x_angle) * np.cos(z_angle), 'X': -1j * phase * np.sin(x_angle) * np.cos(z_angle + axis_angle), 'Y': -1j * phase * np.sin(x_angle) * np.sin(z_angle + axis_angle), 'Z': -1j * phase * np.cos(x_angle) * np.sin(z_angle)}
    i_coefficient = expansion['I']
    x_coefficient = expansion['X']
    y_coefficient = expansion['Y']
    z_coefficient = expansion['Z']
    actual_coefficients = {'I': i_coefficient, 'X': x_coefficient, 'Y': y_coefficient, 'Z': z_coefficient}
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(actual_coefficients[key], expected_coefficients[key], rtol=1e-12, atol=1e-12)
        assert abs(actual_coefficients[key].real) > 0.001
        assert abs(actual_coefficients[key].imag) > 0.001
    paulis = {'I': _I, 'X': _X, 'Y': _Y, 'Z': _Z}
    reconstructed = sum((actual_coefficients[key] * paulis[key] for key in paulis))
    expected_unitary = _phased_xz_matrix_s2(x, z, a)
    np.testing.assert_allclose(reconstructed, expected_unitary, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(reconstructed @ psi, expected_unitary @ psi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_pauli_expansion_unitary_reconstruction_with_gauge_invariance_s2_2():
    x, z, a = (0.37, 0.41, -0.23)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    i_coeff = expansion['I']
    x_coeff = expansion['X']
    y_coeff = expansion['Y']
    z_coeff = expansion['Z']
    paulis = {'I': _I, 'X': _X, 'Y': _Y, 'Z': _Z}
    reconstructed = sum((expansion[key] * paulis[key] for key in paulis))
    expected_unitary = cirq.unitary(gate)
    hs_overlap = np.abs(np.trace(expected_unitary.conj().T @ reconstructed)) / 2.0
    np.testing.assert_allclose(hs_overlap, 1.0, rtol=1e-12, atol=1e-12)
    d = 2
    px_reconstructed = np.real(np.trace(reconstructed.conj().T @ _X @ reconstructed @ _X)) / d
    px_expected = np.real(np.trace(expected_unitary.conj().T @ _X @ expected_unitary @ _X)) / d
    np.testing.assert_allclose(px_reconstructed, px_expected, rtol=1e-12, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r2_unitary_decomposition_inverse_and_density_matrix_round_trip_s3_1():
    x = 0.5
    z = 0.61
    a = -0.27
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    unitary = cirq.unitary(gate)
    z_minus_a = np.diag([1, np.exp(-1j * np.pi * a)])
    x_phase = np.exp(1j * np.pi * x)
    x_power = 0.5 * np.array([[1 + x_phase, 1 - x_phase], [1 - x_phase, 1 + x_phase]], dtype=complex)
    z_a_plus_z = np.diag([1, np.exp(1j * np.pi * (a + z))])
    expected = z_a_plus_z @ x_power @ z_minus_a
    np.testing.assert_allclose(unitary, expected, rtol=1e-12, atol=1e-12)
    q = cirq.LineQubit(0)
    decomposition = list(cirq.decompose_once(gate.on(q)))
    assert len(decomposition) == 3
    assert decomposition[0].gate == cirq.Z ** (-a)
    assert decomposition[1].gate == cirq.X ** x
    assert decomposition[2].gate == cirq.Z ** (a + z)
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(decomposition)), expected, rtol=1e-12, atol=1e-12)
    inverse = gate ** (-1)
    inverse_unitary = cirq.unitary(inverse)
    np.testing.assert_allclose(inverse_unitary, unitary.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inverse_unitary @ unitary, np.eye(2), rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    evolved = unitary @ rho @ unitary.conj().T
    recovered = inverse_unitary @ evolved @ inverse_unitary.conj().T
    np.testing.assert_allclose(recovered, rho, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(evolved, evolved.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.trace(evolved), 1.0, rtol=1e-12, atol=1e-12)
    assert np.linalg.eigvalsh(evolved).min() >= -1e-12

def test_qsc_r2_from_matrix_preserves_generic_complex_unitary_up_to_global_phase_s3_2():
    rng = np.random.default_rng(42)
    ginibre = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q_matrix, r_matrix = np.linalg.qr(ginibre)
    diagonal = np.diag(r_matrix)
    source_unitary = q_matrix * (diagonal / np.abs(diagonal))
    gate = PhasedXZGate.from_matrix(source_unitary)
    actual_unitary = cirq.unitary(gate)
    normalized_overlap = abs(np.trace(source_unitary.conj().T @ actual_unitary)) / 2
    np.testing.assert_allclose(normalized_overlap, 1.0, rtol=1e-12, atol=1e-12)
    paulis = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    expected_transfer = np.array([[np.trace(source_unitary.conj().T @ p @ source_unitary @ q) / 2 for q in paulis] for p in paulis])
    actual_transfer = np.array([[np.trace(actual_unitary.conj().T @ p @ actual_unitary @ q) / 2 for q in paulis] for p in paulis])
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-11, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    expected_state = source_unitary @ psi
    actual_state = actual_unitary @ psi
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=1e-11, atol=1e-12)
    pauli_y = paulis[2]
    expected_y = np.vdot(expected_state, pauli_y @ expected_state)
    actual_y = np.vdot(actual_state, pauli_y @ actual_state)
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-11, atol=1e-12)

def test_qsc_r2_zyz_constructors_match_independent_power_gate_product_s3_3():
    z0 = 0.37
    y = -0.62
    z1 = 0.81
    from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    from_radians = PhasedXZGate.from_zyz_angles(z0_rad=np.pi * z0, y_rad=np.pi * y, z1_rad=np.pi * z1)
    y_phase = np.exp(1j * np.pi * y)
    identity = np.eye(2, dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    y_power = 0.5 * ((1 + y_phase) * identity + (1 - y_phase) * pauli_y)
    z0_power = np.diag([1, np.exp(1j * np.pi * z0)])
    z1_power = np.diag([1, np.exp(1j * np.pi * z1)])
    expected = z1_power @ y_power @ z0_power
    np.testing.assert_allclose(cirq.unitary(from_exponents), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(from_radians), expected, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize(('bad_parameter', 'expected_fragment'), [('x', 'Complex exponent'), ('z', 'Complex exponent'), ('a', 'Complex exponent')])
def test_qsc_r2_parameter_resolution_rejects_each_nonreal_exponent_s3_4(bad_parameter, expected_fragment):
    x_symbol, z_symbol, a_symbol = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x_symbol, z_exponent=z_symbol, axis_phase_exponent=a_symbol)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert cirq.pauli_expansion(gate, default=None) is None
    values = {'x': 0.37, 'z': 0.41, 'a': 0.23}
    values[bad_parameter] = 0.25 + 0.125j
    with pytest.raises(ValueError, match=expected_fragment):
        cirq.resolve_parameters(gate, values)
    resolved = cirq.resolve_parameters(gate, {'x': 0.37, 'z': 0.41, 'a': 0.23})
    assert resolved.x_exponent == 0.37
    assert resolved.z_exponent == 0.41
    assert resolved.axis_phase_exponent == 0.23
    np.testing.assert_allclose(cirq.unitary(resolved).conj().T @ cirq.unitary(resolved), np.eye(2), rtol=1e-12, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r2_pauli_expansion_reads_every_key_and_matches_exact_gate_semantics_s4_1():
    x = 0.37
    z = 0.41
    a = 0.23
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    c_i = expansion['I']
    c_x = expansion['X']
    c_y = expansion['Y']
    c_z = expansion['Z']
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    expected_coefficients = {'I': phase * np.cos(x_angle) * np.cos(z_angle), 'X': -1j * phase * np.sin(x_angle) * np.cos(z_angle + axis_angle), 'Y': -1j * phase * np.sin(x_angle) * np.sin(z_angle + axis_angle), 'Z': -1j * phase * np.cos(x_angle) * np.sin(z_angle)}
    np.testing.assert_allclose(c_i, expected_coefficients['I'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c_x, expected_coefficients['X'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c_y, expected_coefficients['Y'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c_z, expected_coefficients['Z'], rtol=1e-12, atol=1e-12)
    coefficients = np.array([c_i, c_x, c_y, c_z])
    assert np.all(np.abs(coefficients) > 0.001)
    for row in range(4):
        for col in range(row):
            assert not np.isclose(coefficients[row], coefficients[col], rtol=1e-08, atol=1e-09)
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    reconstructed = c_i * identity + c_x * pauli_x + c_y * pauli_y + c_z * pauli_z
    z_minus_a = np.diag([1, np.exp(-1j * np.pi * a)])
    x_phase = np.exp(1j * np.pi * x)
    x_power = 0.5 * np.array([[1 + x_phase, 1 - x_phase], [1 - x_phase, 1 + x_phase]], dtype=complex)
    z_a_plus_z = np.diag([1, np.exp(1j * np.pi * (a + z))])
    independent_unitary = z_a_plus_z @ x_power @ z_minus_a
    np.testing.assert_allclose(reconstructed, independent_unitary, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    projected_coefficients = np.array([np.trace(identity @ independent_unitary) / 2, np.trace(pauli_x @ independent_unitary) / 2, np.trace(pauli_y @ independent_unitary) / 2, np.trace(pauli_z @ independent_unitary) / 2])
    np.testing.assert_allclose(coefficients, projected_coefficients, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(reconstructed @ psi, independent_unitary @ psi, rtol=1e-12, atol=1e-12)
    rho = np.outer(psi, psi.conj())
    np.testing.assert_allclose(reconstructed @ rho @ reconstructed.conj().T, independent_unitary @ rho @ independent_unitary.conj().T, rtol=1e-12, atol=1e-12)
