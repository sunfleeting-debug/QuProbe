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
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_phased_xz_gate_basic_construction_and_properties_s1_1():
    """Test basic gate construction and property access with non-degenerate inputs."""
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    assert gate.axis_phase_exponent == 0.37
    assert gate.x_exponent == 0.73
    assert gate.z_exponent == 0.59
    assert gate._num_qubits_() == 1
    assert gate._qid_shape_() == (2,)
    assert gate._has_unitary_()

def test_phased_xz_gate_unitary_exact_values_non_clifford_s1_2():
    """Test unitary matrix construction for non-Clifford gates with exact complex value assertions."""
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    u = gate._unitary_()
    a = 0.37
    x = 0.73
    z = 0.59
    if x % 1 == 0.5:
        ucx = 0.5 + 0.5j * (-1) ** int(np.floor(x))
        usx = ucx.conjugate()
    else:
        cpxh = 1j ** x
        ucx = cpxh * cpxh.real
        usx = -1j * cpxh * cpxh.imag
    u_expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(u, u_expected, rtol=1e-10, atol=1e-11)

def test_phased_xz_gate_unitary_clifford_special_cases_s1_3():
    """Test unitary matrices for Clifford special cases with exact values."""
    x_gate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=1.0, z_exponent=0.0)
    u_x = x_gate._unitary_()
    expected_x = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(u_x, expected_x, rtol=1e-10, atol=1e-11)
    y_gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=1.0, z_exponent=0.0)
    u_y = y_gate._unitary_()
    expected_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(u_y, expected_y, rtol=1e-10, atol=1e-11)
    z_gate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=1.0)
    u_z = z_gate._unitary_()
    expected_z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(u_z, expected_z, rtol=1e-10, atol=1e-11)

def test_phased_xz_gate_unitary_adjoint_invariance_s1_4():
    """Test unitary adjoint properties using O2: local-unitary invariance."""
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    u = gate._unitary_()
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(2), rtol=1e-10, atol=1e-11)
    inv_gate = gate ** (-1)
    u_inv = inv_gate._unitary_()
    np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-10, atol=1e-11)

def test_phased_xz_gate_pauli_expansion_exact_values_s1_5():
    """Test Pauli expansion with exact complex coefficient assertions."""
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    assert not gate._is_parameterized_()
    expansion = gate._pauli_expansion_()
    x_angle = np.pi * gate.x_exponent / 2
    z_angle = np.pi * gate.z_exponent / 2
    axis_angle = np.pi * gate.axis_phase_exponent
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected_I = phase * cx * np.cos(z_angle)
    expected_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    expected_Z = -1j * phase * cx * np.sin(z_angle)
    assert 'I' in expansion
    assert 'X' in expansion
    assert 'Y' in expansion
    assert 'Z' in expansion
    np.testing.assert_allclose(expansion['I'], expected_I, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(expansion['X'], expected_X, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(expansion['Y'], expected_Y, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(expansion['Z'], expected_Z, rtol=1e-10, atol=1e-11)

def test_phased_xz_gate_parameterized_case_s1_6():
    """Test parameterized gate handling."""
    theta = sympy.Symbol('theta')
    gate = PhasedXZGate(axis_phase_exponent=theta, x_exponent=0.5, z_exponent=0.25)
    assert gate._is_parameterized_()
    assert gate._has_unitary_() is False
    assert gate._unitary_() is None
    assert gate._parameter_names_() == {'theta'}
    resolver = cirq.ParamResolver({'theta': 0.37})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved, PhasedXZGate)
    assert resolved.axis_phase_exponent == 0.37
    assert resolved.x_exponent == 0.5
    assert resolved.z_exponent == 0.25
    assert resolved._has_unitary_()
    u_resolved = resolved._unitary_()
    assert u_resolved is not None
    assert u_resolved.shape == (2, 2)

def test_phased_xz_gate_x_equals_zero_axis_phase_irrelevant_s1_7():
    """Test that axis_phase_exponent is set to 0 when x_exponent=0."""
    gate1 = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.0, z_exponent=0.25)
    gate1_can = gate1._canonical()
    assert gate1_can.x_exponent == 0.0
    assert gate1_can.axis_phase_exponent == 0.0
    assert gate1_can.z_exponent == 0.25

def test_phased_xz_gate_x_equals_1_z_phase_transfer_s1_8():
    """Test that when x=1, z_exponent contributes to axis_phase_exponent."""
    gate1 = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=1.0, z_exponent=0.5)
    gate1_can = gate1._canonical()
    expected_a = 0.37 + 0.5 / 2
    expected_z = 0.0
    assert gate1_can.x_exponent == 1.0
    assert gate1_can.z_exponent == expected_z
    np.testing.assert_allclose(gate1_can.axis_phase_exponent, expected_a, rtol=1e-10, atol=1e-11)

def test_phased_xz_gate_value_equality_gauge_invariance_s1_9():
    """Test value equality respects canonical gauge freedom."""
    gate1 = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=-0.5, z_exponent=0.25)
    gate2 = PhasedXZGate(axis_phase_exponent=1.37, x_exponent=0.5, z_exponent=0.25)
    assert gate1 == gate2
    values1 = gate1._value_equality_values_()
    values2 = gate2._value_equality_values_()
    assert len(values1) == 3
    assert len(values2) == 3
    assert values1 == values2

def test_phased_xz_gate_phase_by_s1_10():
    """Test phase_by operation."""
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    phased_gate = gate._phase_by_(0.25, 0)
    assert phased_gate.axis_phase_exponent == 0.37 + 0.5
    assert phased_gate.x_exponent == gate.x_exponent
    assert phased_gate.z_exponent == gate.z_exponent

def test_phased_xz_gate_with_z_exponent_s1_11():
    """Test with_z_exponent method."""
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    new_gate = gate.with_z_exponent(1.23)
    assert new_gate.axis_phase_exponent == gate.axis_phase_exponent
    assert new_gate.x_exponent == gate.x_exponent
    assert new_gate.z_exponent == 1.23

def test_phased_xz_gate_clifford_detection_s1_12():
    """Test Clifford effect detection with non-Clifford gates."""
    t_gate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.125)
    assert not t_gate._has_stabilizer_effect_()
    assert t_gate.canonical_clifford() is None
    s_gate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.5)
    assert s_gate._has_stabilizer_effect_()
    assert s_gate.canonical_clifford() is not None
    clifford = s_gate.canonical_clifford()
    assert clifford.z_exponent == 0.5

def test_phased_xz_gate_string_formatting_s1_13():
    """Test string representation formatting."""
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    str_repr = str(gate)
    assert 'PhXZ' in str_repr
    repr_str = repr(gate)
    assert 'cirq.PhasedXZGate' in repr_str
    assert 'axis_phase_exponent=0.37' in repr_str
    assert 'x_exponent=0.73' in repr_str
    assert 'z_exponent=0.59' in repr_str

def test_phased_xz_gate_json_serialization_s1_14():
    """Test JSON serialization round-trip."""
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    json_dict = gate._json_dict_()
    assert 'axis_phase_exponent' in json_dict
    assert 'x_exponent' in json_dict
    assert 'z_exponent' in json_dict
    circuit_gate = cirq.read_json(json_text=cirq.to_json(gate))
    assert circuit_gate == gate

def test_phased_xz_gate_non_commuting_pairs_s1_15():
    """Test non-commuting gate pairs using O2 invariance."""
    gate1 = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    gate2 = PhasedXZGate(axis_phase_exponent=0.29, x_exponent=0.61, z_exponent=0.43)
    u1 = gate1._unitary_()
    u2 = gate2._unitary_()
    commutator = u1 @ u2 - u2 @ u1
    norm = np.linalg.norm(commutator)
    assert norm > 1e-06
    gate3 = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.5)
    gate4 = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.25)
    u3 = gate3._unitary_()
    u4 = gate4._unitary_()
    commutator_z = u3 @ u4 - u4 @ u3
    np.testing.assert_allclose(commutator_z, np.zeros((2, 2)), rtol=1e-10, atol=1e-11)

def test_phased_xz_gate_global_phase_invariance_s1_16():
    """Test that gates differing by global phase are equivalent."""
    gate1 = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    u1 = gate1._unitary_()
    phase = np.exp(1j * np.pi / 4)
    u2 = phase * u1
    gate2 = PhasedXZGate.from_matrix(u2)
    u2_recovered = gate2._unitary_()
    overlap = abs(np.trace(u1.conj().T @ u2_recovered)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_phased_xz_gate_decomposition_vs_unitary_s2_1():
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    q = cirq.LineQubit(0)
    decomp_ops = list(gate._decompose_([q]))
    assert len(decomp_ops) == 3
    assert all((op.qubits == (q,) for op in decomp_ops))
    u_decomp = cirq.unitary(cirq.Circuit(decomp_ops))
    u_direct = gate._unitary_()
    overlap = abs(np.trace(u_direct.conj().T @ u_decomp)) / u_direct.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-11)
    paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))

    def pauli_transfer(u):
        d = u.shape[0]
        return np.array([[np.real(np.trace(u.conj().T @ p @ u @ q_op)) / d for q_op in paulis] for p in paulis])
    np.testing.assert_allclose(pauli_transfer(u_decomp), pauli_transfer(u_direct), rtol=1e-10, atol=1e-11)

def test_phased_xz_gate_from_matrix_round_trip_s2_2():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(a)
    phases = np.diag(r) / np.abs(np.diag(r))
    u_target = q * phases
    gate = PhasedXZGate.from_matrix(u_target)
    u_recovered = gate._unitary_()
    overlap = abs(np.trace(u_target.conj().T @ u_recovered)) / u_target.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))

    def pauli_transfer(u):
        d = u.shape[0]
        return np.array([[np.real(np.trace(u.conj().T @ p @ u @ q_op)) / d for q_op in paulis] for p in paulis])
    np.testing.assert_allclose(pauli_transfer(u_recovered), pauli_transfer(u_target), rtol=1e-06, atol=1e-07)

def test_phased_xz_gate_canonicalization_symmetries_s2_3():
    gate1 = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=-0.5, z_exponent=0.25)
    gate2 = PhasedXZGate(axis_phase_exponent=1.37, x_exponent=0.5, z_exponent=0.25)
    gate3 = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=1.7, z_exponent=0.25)
    gate4 = PhasedXZGate(axis_phase_exponent=1.37, x_exponent=0.3, z_exponent=0.25)
    gate1_can = gate1._canonical()
    gate2_can = gate2._canonical()
    gate3_can = gate3._canonical()
    gate4_can = gate4._canonical()
    np.testing.assert_allclose([gate1_can.axis_phase_exponent, gate1_can.x_exponent, gate1_can.z_exponent], [-0.63, 0.5, 0.25], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([gate3_can.axis_phase_exponent, gate3_can.x_exponent, gate3_can.z_exponent], [-0.63, 0.3, 0.25], rtol=1e-12, atol=1e-12)
    assert cirq.approx_eq(gate1_can, gate2_can, atol=1e-12)
    assert cirq.approx_eq(gate3_can, gate4_can, atol=1e-12)
    paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))

    def pauli_transfer(u):
        d = u.shape[0]
        return np.array([[np.real(np.trace(u.conj().T @ p @ u @ q_op)) / d for q_op in paulis] for p in paulis])
    for original, canonical in ((gate1, gate1_can), (gate2, gate2_can), (gate3, gate3_can), (gate4, gate4_can)):
        u_original = original._unitary_()
        u_canonical = canonical._unitary_()
        overlap = abs(np.trace(u_original.conj().T @ u_canonical)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(pauli_transfer(u_original), pauli_transfer(u_canonical), rtol=1e-10, atol=1e-11)

def test_phased_xz_gate_approximate_equality_s2_4():
    gate1 = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    gate2 = PhasedXZGate(axis_phase_exponent=0.3700001, x_exponent=0.7300001, z_exponent=0.5900001)
    assert gate1 != gate2
    assert cirq.approx_eq(gate1, gate2, atol=1e-05)
    assert not cirq.approx_eq(gate1, gate2, atol=1e-08)

def test_phased_xz_gate_pow_operations_s2_5():
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.59)
    gate_pow1 = gate ** 1
    assert gate_pow1 == gate
    gate_pow_neg1 = gate ** (-1)
    u_gate = gate._unitary_()
    u_inv = gate_pow_neg1._unitary_()
    paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    for product in (u_gate @ u_inv, u_inv @ u_gate):
        overlap = abs(np.trace(product)) / product.shape[0]
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-11)
        transfer = np.array([[np.real(np.trace(product.conj().T @ p @ product @ q_op)) / 2 for q_op in paulis] for p in paulis])
        np.testing.assert_allclose(transfer, np.eye(4), rtol=1e-10, atol=1e-11)
    with pytest.raises(TypeError, match='unsupported operand type'):
        _ = gate ** 0.5

# === Segment 3 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.circuits import qasm_output
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_noobs_r2_unitary_matches_independent_zxz_formula_and_special_half_turns_s3_1():
    identity = np.eye(2, dtype=complex)
    for x in (-1.5, -0.5, 0.5, 1.5, 2.5, 0.37):
        z = -0.61
        a = 0.23
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        x_phase = np.exp(1j * np.pi * x)
        x_matrix = 0.5 * np.array([[1 + x_phase, 1 - x_phase], [1 - x_phase, 1 + x_phase]], dtype=complex)
        z_before = np.diag([1, np.exp(-1j * np.pi * a)])
        z_after = np.diag([1, np.exp(1j * np.pi * (a + z))])
        expected = z_after @ x_matrix @ z_before
        actual = cirq.unitary(gate)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual.conj().T @ actual, identity, rtol=1e-12, atol=1e-12)
        assert np.isclose(abs(np.linalg.det(actual)), 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_unitary_and_decomposition_have_identical_complex_action_s3_2():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.61, axis_phase_exponent=0.23)
    operations = list(gate._decompose_((q,)))
    assert operations == [cirq.Z(q) ** (-0.23), cirq.X(q) ** 0.37, cirq.Z(q) ** (-0.38)]
    direct = cirq.unitary(gate)
    decomposed = cirq.unitary(cirq.Circuit(operations))
    np.testing.assert_allclose(decomposed, direct, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(decomposed @ psi, direct @ psi, rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = raw @ raw.conj().T
    rho /= np.trace(rho)
    np.testing.assert_allclose(decomposed @ rho @ decomposed.conj().T, direct @ rho @ direct.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_canonical_xza_helper_exact_boundary_and_zero_axis_rules_s3_3():
    cases = [((-0.5, 2.5, -0.25), (0.5, 0.5, 0.75)), ((0.0, -0.5, 1.2), (0.0, 1.5, 0.0)), ((1.5, -0.5, 0.25), (0.5, 1.5, 1.25)), ((1.0, 0.5, 0.25), (1.0, 0.0, 0.5)), ((2.0, 3.5, 1.75), (0.0, 1.5, 0.0))]
    for parameters, expected in cases:
        np.testing.assert_allclose(_canonical_xza_mod_2(*parameters), expected, rtol=0, atol=1e-12)

def test_qsc_noobs_r2_from_zyz_angles_matches_independent_matrix_product_s3_4():
    z0 = 0.37
    y = -0.73
    z1 = 1.11

    def z_pow(exponent):
        return np.diag([1, np.exp(1j * np.pi * exponent)])
    y_phase = np.exp(1j * np.pi * y)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    y_pow = 0.5 * ((1 + y_phase) * np.eye(2, dtype=complex) + (1 - y_phase) * pauli_y)
    expected = z_pow(z1) @ y_pow @ z_pow(z0)
    from_exponents = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    from_angles = PhasedXZGate.from_zyz_angles(z0_rad=np.pi * z0, y_rad=np.pi * y, z1_rad=np.pi * z1)
    np.testing.assert_allclose(cirq.unitary(from_exponents), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(from_angles), expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_from_generic_complex_matrix_preserves_channel_and_pauli_transfer_s3_5():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    original, triangular = np.linalg.qr(raw)
    phases = np.diag(triangular) / np.abs(np.diag(triangular))
    original = original * phases
    reconstructed_gate = PhasedXZGate.from_matrix(original)
    reconstructed = cirq.unitary(reconstructed_gate)
    overlap = abs(np.trace(original.conj().T @ reconstructed)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-12, atol=1e-12)
    raw_rho = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = raw_rho @ raw_rho.conj().T
    rho /= np.trace(rho)
    np.testing.assert_allclose(reconstructed @ rho @ reconstructed.conj().T, original @ rho @ original.conj().T, rtol=1e-11, atol=1e-12)
    paulis = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    for pauli in paulis:
        np.testing.assert_allclose(reconstructed.conj().T @ pauli @ reconstructed, original.conj().T @ pauli @ original, rtol=1e-11, atol=1e-12)

def test_qsc_noobs_r2_inverse_and_phase_by_obey_exact_matrix_identities_s3_6():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.61, axis_phase_exponent=0.23)
    unitary = cirq.unitary(gate)
    assert gate ** 1 is gate
    inverse = gate ** (-1)
    np.testing.assert_allclose(cirq.unitary(inverse), unitary.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(inverse ** (-1)), unitary, rtol=1e-12, atol=1e-12)
    assert gate.__pow__(0.5) is NotImplemented
    phase_turns = 0.19
    phased = gate._phase_by_(phase_turns, 0)
    z_left = np.diag([1, np.exp(2j * np.pi * phase_turns)])
    z_right = np.diag([1, np.exp(-2j * np.pi * phase_turns)])
    np.testing.assert_allclose(cirq.unitary(phased), z_left @ unitary @ z_right, rtol=1e-12, atol=1e-12)
    assert phased.axis_phase_exponent == pytest.approx(0.61)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent
    with pytest.raises(AssertionError):
        gate._phase_by_(phase_turns, 1)

def test_qsc_noobs_r2_pauli_expansion_reconstructs_full_complex_unitary_s3_7():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.61, axis_phase_exponent=0.23)
    expansion = gate._pauli_expansion_()
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[key] * matrix for key, matrix in paulis.items()))
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    assert all((abs(expansion[key]) > 0.001 for key in paulis))
    zero_x = PhasedXZGate(x_exponent=0.0, z_exponent=0.4, axis_phase_exponent=0.73)
    zero_expansion = zero_x._pauli_expansion_()
    np.testing.assert_allclose(zero_expansion['X'], 0.0, atol=1e-14)
    np.testing.assert_allclose(zero_expansion['Y'], 0.0, atol=1e-14)
    np.testing.assert_allclose(sum((zero_expansion[key] * matrix for key, matrix in paulis.items())), cirq.unitary(zero_x), rtol=1e-12, atol=1e-12)
    symbolic = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.3)
    assert symbolic._pauli_expansion_() is NotImplemented

def test_qsc_noobs_r2_parameter_resolution_converts_real_numbers_and_rejects_complex_s3_8():
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert gate._is_parameterized_()
    assert gate._parameter_names_() == {'x', 'z', 'a'}
    assert not gate._has_unitary_()
    assert gate._unitary_() is None
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'x': 1, 'z': -2, 'a': 3}), recursive=True)
    assert type(resolved.x_exponent) is float
    assert type(resolved.z_exponent) is float
    assert type(resolved.axis_phase_exponent) is float
    assert (resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent) == (1.0, -2.0, 3.0)
    assert resolved._has_unitary_()
    complex_cases = [(PhasedXZGate(x_exponent=0.1, z_exponent=z, axis_phase_exponent=0.2), {'z': 0.3 + 0.4j}), (PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2), {'x': -0.2 + 0.5j}), (PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=a), {'a': 0.7 - 0.1j})]
    for complex_gate, values in complex_cases:
        with pytest.raises(ValueError, match='Complex exponent .* not allowed in cirq\\.PhasedXZGate'):
            complex_gate._resolve_parameters_(cirq.ParamResolver(values), recursive=True)

def test_qsc_noobs_r2_clifford_table_is_complete_and_every_key_maps_paulis_s3_9():
    quarters = [0.0, 0.5, 1.0, 1.5]
    expected = {(0.0, z, 0.0) for z in quarters} | {(0.5, z, a) for z in quarters for a in quarters} | {(1.0, 0.0, a / 4) for a in range(8)}
    actual = _clifford_as_phasedzx_params()
    assert actual == frozenset(expected)
    assert len(actual) == 28
    assert _clifford_as_phasedzx_params() is actual
    paulis = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    for x, z, a in actual:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert gate._has_stabilizer_effect_()
        assert gate.canonical_clifford() is gate
        unitary = cirq.unitary(gate)
        for source_pauli in paulis:
            transformed = unitary @ source_pauli @ unitary.conj().T
            coefficients = np.array([np.trace(target.conj().T @ transformed) / 2 for target in paulis])
            np.testing.assert_allclose(np.sort(np.abs(coefficients)), [0.0, 0.0, 1.0], rtol=1e-10, atol=1e-10)
            nonzero = coefficients[np.argmax(np.abs(coefficients))]
            np.testing.assert_allclose(abs(nonzero.real), 1.0, atol=1e-10)
            np.testing.assert_allclose(nonzero.imag, 0.0, atol=1e-10)

def test_qsc_noobs_r2_clifford_tolerance_and_non_clifford_boundaries_s3_10():
    epsilon = 5e-09
    near = PhasedXZGate(x_exponent=0.5 + epsilon, z_exponent=1.0 - epsilon, axis_phase_exponent=1.5 + epsilon)
    assert near._has_stabilizer_effect_()
    canonical = near.canonical_clifford()
    assert canonical is not near
    assert (canonical.x_exponent, canonical.z_exponent, canonical.axis_phase_exponent) == (0.5, 1.0, 1.5)
    assert canonical._has_stabilizer_effect_()
    outside_tolerance = PhasedXZGate(x_exponent=0.5 + 2e-08, z_exponent=1.0, axis_phase_exponent=1.5)
    assert not outside_tolerance._has_stabilizer_effect_()
    assert outside_tolerance.canonical_clifford() is None
    generic = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not generic._has_stabilizer_effect_()
    assert generic.canonical_clifford() is None
    symbolic = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not symbolic._has_stabilizer_effect_()
    assert symbolic.canonical_clifford() is None

def test_qsc_noobs_r2_zero_phase_qid_shape_with_z_and_protocol_metadata_s3_11():
    z = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.91)
    replaced = gate.with_z_exponent(z)
    assert gate._num_qubits_() == 1
    assert cirq.qid_shape(gate) == (2,)
    assert gate._canonical().axis_phase_exponent == 0
    assert replaced.x_exponent == 0.0
    assert replaced.axis_phase_exponent == 0.91
    assert replaced.z_exponent == z
    assert replaced._parameter_names_() == {'z'}
    json_dict = gate._json_dict_()
    assert json_dict == {'axis_phase_exponent': 0.91, 'x_exponent': 0.0, 'z_exponent': 0.0}
    reconstructed = eval(repr(gate), {'cirq': cirq})
    assert reconstructed == gate
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=0, atol=0)

def test_qsc_noobs_r2_qasm_parameters_match_documented_u_gate_mapping_s3_12():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.61, axis_phase_exponent=0.23)
    args = cirq.QasmArgs(version='2.0', precision=10, qubit_id_map={q: 'q[0]'})
    actual = gate._qasm_(args, (q,))
    expected_gate = qasm_output.QasmUGate(lmda=0.27, theta=0.37, phi=-0.88)
    expected = cirq.qasm(expected_gate, args=args, qubits=(q,))
    assert actual == expected
    assert 'q[0]' in actual
    assert actual.endswith(';\n')
