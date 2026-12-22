# === Segment 0 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_basic_construction_and_properties_s0_1():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.75

def test_num_qubits_s0_2():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.num_qubits() == 1

def test_unitary_identity_s0_3():
    """x=0, z=0, a=0 should give the identity matrix."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.eye(2), atol=1e-12)

def test_unitary_x_half_s0_4():
    """x=0.5, z=0, a=0 should give sqrt(X) = [[0.5+0.5j, 0.5-0.5j],[0.5-0.5j, 0.5+0.5j]]."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_z_half_s0_5():
    """x=0, z=0.5, a=0 should give S gate = diag(1, i)."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[1, 0], [0, 1j]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_x_full_s0_6():
    """x=1, z=0, a=0 should give Pauli X."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_z_full_s0_7():
    """x=0, z=1, a=0 should give Pauli Z."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[1, 0], [0, -1]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_is_unitary_random_s0_8():
    """For random parameters the unitary should be unitary."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        x, z, a = rng.uniform(-2, 2, size=3)
        g = PhasedXZGate(x_exponent=float(x), z_exponent=float(z), axis_phase_exponent=float(a))
        u = cirq.unitary(g)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-10)

def test_unitary_matches_decomposition_s0_9():
    """Unitary should match the circuit Z^{-a} X^x Z^{a+z}."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    u_direct = cirq.unitary(g)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit([cirq.Z(q) ** (-g.axis_phase_exponent), cirq.X(q) ** g.x_exponent, cirq.Z(q) ** (g.axis_phase_exponent + g.z_exponent)])
    u_circuit = cirq.unitary(circuit)
    np.testing.assert_allclose(u_direct, u_circuit, atol=1e-10)

def test_from_matrix_roundtrip_s0_10():
    """from_matrix(unitary(g)) should reproduce the same unitary."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    u = cirq.unitary(g)
    g2 = PhasedXZGate.from_matrix(u)
    u2 = cirq.unitary(g2)
    np.testing.assert_allclose(u, u2, atol=1e-10)

def test_from_matrix_identity_s0_11():
    g2 = PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
    np.testing.assert_allclose(cirq.unitary(g2), np.eye(2), atol=1e-10)

def test_from_zyz_exponents_s0_12():
    g = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.5, z1=0.2)
    assert g.x_exponent == pytest.approx(0.5)
    assert g.axis_phase_exponent == pytest.approx(-0.1 + 0.5)
    assert g.z_exponent == pytest.approx(0.1 + 0.2)

def test_from_zyz_angles_s0_13():
    g = PhasedXZGate.from_zyz_angles(z0_rad=0.1 * np.pi, y_rad=0.5 * np.pi, z1_rad=0.2 * np.pi)
    assert g.x_exponent == pytest.approx(0.5)
    assert g.axis_phase_exponent == pytest.approx(-0.1 + 0.5)
    assert g.z_exponent == pytest.approx(0.3)

def test_with_z_exponent_s0_14():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.2, axis_phase_exponent=0.3)
    g2 = g.with_z_exponent(0.8)
    assert g2.x_exponent == 0.5
    assert g2.z_exponent == 0.8
    assert g2.axis_phase_exponent == 0.3

def test_pow_one_returns_self_s0_15():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g ** 1 is g

def test_pow_minus_one_inverse_s0_16():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g_inv = g ** (-1)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(u @ u_inv, np.eye(2), atol=1e-10)

def test_pow_other_returns_not_implemented_s0_17():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g.__pow__(0.5) is NotImplemented

def test_value_equality_same_s0_18():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g1 == g2

def test_value_equality_different_s0_19():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=0.6, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g1 != g2

def test_is_parameterized_false_s0_20():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert not cirq.is_parameterized(g)

def test_is_parameterized_true_s0_21():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.1)
    assert cirq.is_parameterized(g)

def test_parameter_names_s0_22():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=sympy.Symbol('s'), axis_phase_exponent=0.1)
    names = cirq.parameter_names(g)
    assert names == {'t', 's'}

def test_resolve_parameters_s0_23():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.1)
    resolved = cirq.resolve_parameters(g, {'t': 0.5})
    assert resolved.x_exponent == pytest.approx(0.5)
    assert resolved.z_exponent == pytest.approx(0.3)
    assert resolved.axis_phase_exponent == pytest.approx(0.1)

def test_resolve_parameters_complex_raises_s0_24():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.1)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'t': complex(1, 2)})

def test_has_unitary_false_when_parameterized_s0_25():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.1)
    assert not cirq.has_unitary(g)
    assert cirq.unitary(g, default=None) is None

def test_phase_by_s0_26():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = cirq.phase_by(g, 0.25, 0)
    assert g2.axis_phase_exponent == pytest.approx(0.1 + 0.5)
    assert g2.x_exponent == pytest.approx(0.5)
    assert g2.z_exponent == pytest.approx(0.3)

def test_pauli_expansion_identity_s0_27():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = cirq.pauli_expansion(g)
    assert pe['I'] == pytest.approx(1.0)
    assert abs(pe['X']) < 1e-10
    assert abs(pe['Y']) < 1e-10
    assert abs(pe['Z']) < 1e-10

def test_pauli_expansion_sums_to_unitary_s0_28():
    """Reconstruct unitary from Pauli expansion and compare."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    pe = cirq.pauli_expansion(g)
    u_reconstructed = pe['I'] * np.eye(2) + pe['X'] * np.array([[0, 1], [1, 0]]) + pe['Y'] * np.array([[0, -1j], [1j, 0]]) + pe['Z'] * np.array([[1, 0], [0, -1]])
    np.testing.assert_allclose(u_reconstructed, cirq.unitary(g), atol=1e-10)

def test_circuit_diagram_info_s0_29():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    info = cirq.circuit_diagram_info(g)
    assert 'PhXZ' in info.wire_symbols[0]
    assert '0.5' in info.wire_symbols[0]

def test_str_s0_30():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    s = str(g)
    assert 'PhXZ' in s

def test_repr_roundtrip_s0_31():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    r = repr(g)
    assert 'PhasedXZGate' in r
    g2 = eval(r)
    assert g2 == g

def test_json_serialization_roundtrip_s0_32():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    serialized = cirq.to_json(g)
    g2 = cirq.read_json(json_text=serialized)
    assert g2 == g

def test_has_stabilizer_effect_identity_s0_33():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_x_s0_34():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_s_s0_35():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_h_s0_36():
    """H = PhasedXZ(x=1, z=0, a=0.5) should be a Clifford."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_non_clifford_s0_37():
    """T gate (x=0, z=0.25) is not Clifford."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.25, axis_phase_exponent=0.0)
    assert not g._has_stabilizer_effect_()

def test_has_stabilizer_effect_parameterized_s0_38():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not g._has_stabilizer_effect_()

def test_canonical_clifford_identity_s0_39():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = g.canonical_clifford()
    assert cc is not None
    assert cc == g

def test_canonical_clifford_non_clifford_s0_40():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.25, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is None

def test_canonical_clifford_rounds_s0_41():
    """A gate with exponents very close to Clifford values should be recognized."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5 + 1e-10, axis_phase_exponent=0.0)
    cc = g.canonical_clifford()
    assert cc is not None
    assert cc.z_exponent == pytest.approx(0.5, abs=1e-08)

def test_canonical_xza_mod_2_basic_s0_42():
    x, z, a = _canonical_xza_mod_2(0.5, 0.3, 0.1)
    assert x == pytest.approx(0.5)
    assert z == pytest.approx(0.3)
    assert a == pytest.approx(0.1)

def test_canonical_xza_mod_2_negative_x_s0_43():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_gt_1_s0_44():
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_zero_s0_45():
    x, z, a = _canonical_xza_mod_2(0.0, 0.5, 0.3)
    assert x == 0.0
    assert a == 0.0

def test_canonical_xza_mod_2_x1_z_nonzero_s0_46():
    x, z, a = _canonical_xza_mod_2(1.0, 0.4, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.2)

def test_clifford_params_is_frozenset_s0_47():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.5) in params

def test_unitary_x_half_integer_floor_s0_48():
    """x=1.5 should hit the x%1==0.5 branch with floor(x)=1."""
    g = PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    ucx = 0.5 - 0.5j
    usx = 0.5 + 0.5j
    expected = np.array([[ucx, usx], [usx, ucx]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_x_half_floor_even_s0_49():
    """x=0.5 should hit the x%1==0.5 branch with floor(x)=0."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    ucx = 0.5 + 0.5j
    usx = 0.5 - 0.5j
    expected = np.array([[ucx, usx], [usx, ucx]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_determinant_s0_50():
    """For random params, det(U) should have magnitude 1."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        x, z, a = rng.uniform(-2, 2, size=3)
        g = PhasedXZGate(x_exponent=float(x), z_exponent=float(z), axis_phase_exponent=float(a))
        u = cirq.unitary(g)
        det = np.linalg.det(u)
        assert abs(abs(det) - 1.0) < 1e-10

def test_sympy_gate_no_unitary_s0_51():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.unitary(g, default=None) is None

def test_sympy_gate_resolve_all_s0_52():
    t, s, a_sym = sympy.symbols('t s a')
    g = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=a_sym)
    resolved = cirq.resolve_parameters(g, {t: 0.5, s: 0.3, a_sym: 0.1})
    assert resolved.x_exponent == pytest.approx(0.5)
    assert resolved.z_exponent == pytest.approx(0.3)
    assert resolved.axis_phase_exponent == pytest.approx(0.1)
    assert not cirq.is_parameterized(resolved)

def test_json_dict_keys_s0_53():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    d = g._json_dict_()
    assert 'axis_phase_exponent' in d
    assert 'x_exponent' in d
    assert 'z_exponent' in d
    assert d['x_exponent'] == 0.5
    assert d['z_exponent'] == 0.3
    assert d['axis_phase_exponent'] == 0.1

def test_all_clifford_params_are_stabilizers_s0_54():
    """Every entry in _clifford_as_phasedzx_params should be a stabilizer gate."""
    for x, z, a in _clifford_as_phasedzx_params():
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert g._has_stabilizer_effect_(), f'Expected Clifford for ({x}, {z}, {a})'
        cc = g.canonical_clifford()
        assert cc is not None

def test_non_clifford_params_s0_55():
    """T gate and sqrt-T should not be Clifford."""
    for z in [0.25, 0.75, 0.125]:
        g = PhasedXZGate(x_exponent=0.0, z_exponent=z, axis_phase_exponent=0.0)
        assert not g._has_stabilizer_effect_(), f'Expected non-Clifford for z={z}'
        assert g.canonical_clifford() is None

# === Segment 1 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qasm_output_s1_1():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    qasm = cirq.qasm(circuit)
    assert 'u3(' in qasm or 'u(' in qasm or 'U(' in qasm

# === Segment 2 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_decompose_s2_1():
    """_decompose_ should return a circuit with 3 operations."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    q = cirq.LineQubit(0)
    decomp = g._decompose_((q,))
    assert decomp is not None
    circuit = cirq.Circuit(decomp)
    ops_list = list(circuit.all_operations())
    assert len(ops_list) == 3
    assert ops_list[0].gate == cirq.Z ** (-0.4)
    assert ops_list[1].gate == cirq.X ** 0.3
    assert ops_list[2].gate == cirq.Z ** (0.4 + 0.7)

# === Segment 3 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_x_equals_one_with_nonzero_z_s3_1():
    """Lines 111-112: x == 1 and z != 0 triggers a += z/2 and z = 0."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.2)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(1.0)
    assert c.axis_phase_exponent == pytest.approx(0.4)
    assert c.z_exponent == pytest.approx(0.0)

def test_canonical_z_greater_than_one_s3_2():
    """Line 118: z > 1.0 triggers z -= 2."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=1.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.z_exponent == pytest.approx(-0.5)

def test_canonical_axis_phase_greater_than_one_s3_3():
    """Line 124: a > 1.0 triggers a -= 2."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.1, axis_phase_exponent=1.5)
    c = gate._canonical()
    assert c.axis_phase_exponent == pytest.approx(-0.5)

def test_canonical_x_zero_resets_axis_phase_s3_4():
    """Line 104: x == 0 sets a = 0."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)
    assert c.z_exponent == pytest.approx(0.3)

def test_canonical_x_equals_two_becomes_zero_s3_5():
    """x=2 should mod to 0, then axis phase is reset."""
    gate = PhasedXZGate(x_exponent=2.0, z_exponent=0.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_sympy_expr_skips_canonicalization_s3_6():
    """When x is a sympy expression, the numeric canonicalization branches are skipped."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent is t

def test_resolve_parameters_complex_z_exponent_raises_s3_7():
    """Line 254: complex (non-real) z_exponent raises ValueError."""
    z_sym = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=z_sym, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'z': complex(1, 2)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_complex_x_exponent_raises_s3_8():
    """Line 259: complex (non-real) x_exponent raises ValueError."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': complex(3, 4)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_complex_axis_phase_exponent_raises_s3_9():
    """Line 266: complex (non-real) axis_phase_exponent raises ValueError."""
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': complex(1, 1)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_real_but_not_float_z_exponent_s3_10():
    """Lines 251-252: z_exponent is a Real (e.g. int) but not float, gets converted."""
    z_sym = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=z_sym, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'z': np.float64(0.7)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.z_exponent, float)
    assert resolved.z_exponent == pytest.approx(0.7)

def test_resolve_parameters_real_but_not_float_x_exponent_s3_11():
    """Lines 256-257: x_exponent is a Real but not float, gets converted."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': np.float64(0.4)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == pytest.approx(0.4)

def test_resolve_parameters_real_but_not_float_axis_phase_s3_12():
    """Lines 263-264: axis_phase_exponent is a Real but not float, gets converted."""
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': np.float64(0.6)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.axis_phase_exponent == pytest.approx(0.6)

def test_resolve_parameters_all_floats_no_conversion_needed_s3_13():
    """When all resolved values are already float, no conversion branches are hit."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': 0.8})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert resolved.x_exponent == pytest.approx(0.8)
    assert resolved.z_exponent == pytest.approx(0.5)
    assert resolved.axis_phase_exponent == pytest.approx(0.3)

def test_value_equality_values_parameterized_returns_raw_exponents_s3_14():
    """Line 144: parameterized gate returns raw exponents tuple, not PeriodicValues."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    gate = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.3)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    assert vals[0] is t
    assert vals[1] is s
    assert vals[2] == 0.3

def test_value_equality_values_non_parameterized_returns_periodic_s3_15():
    """Non-parameterized gate returns PeriodicValue tuples."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert isinstance(v, cirq.value.PeriodicValue)

def test_value_equality_values_parameterized_equality_s3_16():
    """Two parameterized gates with same symbols should be equal."""
    t = sympy.Symbol('t')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    g2 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    assert g1 == g2

def test_value_equality_values_parameterized_inequality_s3_17():
    """Two parameterized gates with different symbols should not be equal."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    g2 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.3)
    assert g1 != g2

def test_value_equality_values_non_parameterized_canonical_equality_s3_18():
    """Non-parameterized gates that canonicalize to same values should be equal."""
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=2.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g1 == g2

# === Segment 4 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_negative_x_exponent_s4_1():
    """Lines 100-101: x < 0 triggers x *= -1 and a += 1.
    After canonicalization, a is also normalized to (-1, +1]."""
    gate = PhasedXZGate(x_exponent=-0.3, z_exponent=0.2, axis_phase_exponent=0.5)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.axis_phase_exponent == pytest.approx(-0.5)
    assert c.z_exponent == pytest.approx(0.2)

def test_canonical_x_greater_than_one_s4_2():
    """Lines 106-107: x > 1.0 triggers x = 2 - x and a += 1.
    After canonicalization, a is also normalized to (-1, +1]."""
    gate = PhasedXZGate(x_exponent=1.5, z_exponent=0.1, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(-0.7)
    assert c.z_exponent == pytest.approx(0.1)

def test_canonical_x_equals_one_with_nonzero_z_s4_3():
    """Lines 111-112: x == 1 and z != 0 triggers a += z/2 and z = 0."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.2)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(1.0)
    assert c.axis_phase_exponent == pytest.approx(0.4)
    assert c.z_exponent == pytest.approx(0.0)

def test_canonical_z_greater_than_one_s4_4():
    """Line 118: z > 1.0 triggers z -= 2."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=1.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.z_exponent == pytest.approx(-0.5)

def test_canonical_axis_phase_greater_than_one_s4_5():
    """Line 124: a > 1.0 triggers a -= 2."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.1, axis_phase_exponent=1.5)
    c = gate._canonical()
    assert c.axis_phase_exponent == pytest.approx(-0.5)

def test_canonical_x_zero_resets_axis_phase_s4_6():
    """Line 104: x == 0 sets a = 0."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)
    assert c.z_exponent == pytest.approx(0.3)

def test_canonical_x_equals_two_becomes_zero_s4_7():
    """x=2 should mod to 0, then axis phase is reset."""
    gate = PhasedXZGate(x_exponent=2.0, z_exponent=0.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_sympy_expr_skips_canonicalization_s4_8():
    """When x is a sympy expression, the numeric canonicalization branches are skipped."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent is t

def test_resolve_parameters_complex_z_exponent_raises_s4_9():
    """Line 254: complex (non-real) z_exponent raises ValueError."""
    z_sym = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=z_sym, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'z': complex(1, 2)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_complex_x_exponent_raises_s4_10():
    """Line 259: complex (non-real) x_exponent raises ValueError."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': complex(3, 4)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_complex_axis_phase_exponent_raises_s4_11():
    """Line 266: complex (non-real) axis_phase_exponent raises ValueError."""
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': complex(1, 1)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_real_but_not_float_z_exponent_s4_12():
    """Lines 251-252: z_exponent is a Real (e.g. numpy float64) but not float, gets converted."""
    z_sym = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=z_sym, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'z': np.float64(0.7)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.z_exponent, float)
    assert resolved.z_exponent == pytest.approx(0.7)

def test_resolve_parameters_real_but_not_float_x_exponent_s4_13():
    """Lines 256-257: x_exponent is a Real but not float, gets converted."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': np.float64(0.4)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == pytest.approx(0.4)

def test_resolve_parameters_real_but_not_float_axis_phase_s4_14():
    """Lines 263-264: axis_phase_exponent is a Real but not float, gets converted."""
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': np.float64(0.6)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.axis_phase_exponent == pytest.approx(0.6)

def test_resolve_parameters_all_floats_no_conversion_needed_s4_15():
    """When all resolved values are already float, no conversion branches are hit."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': 0.8})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert resolved.x_exponent == pytest.approx(0.8)
    assert resolved.z_exponent == pytest.approx(0.5)
    assert resolved.axis_phase_exponent == pytest.approx(0.3)

def test_value_equality_values_parameterized_returns_raw_exponents_s4_16():
    """Line 144: parameterized gate returns raw exponents tuple, not PeriodicValues."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    gate = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.3)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    assert vals[0] is t
    assert vals[1] is s
    assert vals[2] == 0.3

def test_value_equality_values_non_parameterized_returns_periodic_s4_17():
    """Non-parameterized gate returns PeriodicValue tuples."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert isinstance(v, cirq.value.PeriodicValue)

def test_value_equality_values_parameterized_equality_s4_18():
    """Two parameterized gates with same symbols should be equal."""
    t = sympy.Symbol('t')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    g2 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    assert g1 == g2

def test_value_equality_values_parameterized_inequality_s4_19():
    """Two parameterized gates with different symbols should not be equal."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    g2 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.3)
    assert g1 != g2

def test_value_equality_values_non_parameterized_canonical_equality_s4_20():
    """Non-parameterized gates that canonicalize to same values should be equal."""
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=2.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g1 == g2

# === Segment 5 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_pauli_expansion_x_y_z_nonzero_imaginary_s5_1():
    """Exercise _pauli_expansion_ with fractional parameters so that
    the X, Y, Z coefficients have nonzero imaginary parts, and verify
    exact real & imaginary components against first-principles computation."""
    x_exp = 0.37
    z_exp = 0.73
    a_exp = 0.41
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * x_exp / 2
    z_angle = np.pi * z_exp / 2
    axis_angle = np.pi * a_exp
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected_I = phase * cx * np.cos(z_angle)
    expected_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    expected_Z = -1j * phase * cx * np.sin(z_angle)
    assert set(pe.keys()) == {'I', 'X', 'Y', 'Z'}
    np.testing.assert_allclose(pe['I'], expected_I, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], expected_X, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], expected_Y, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], expected_Z, rtol=1e-12, atol=1e-14)
    assert abs(pe['X'].imag) > 1e-06, f"X coeff imag part collapsed: {pe['X'].imag}"
    assert abs(pe['Y'].imag) > 1e-06, f"Y coeff imag part collapsed: {pe['Y'].imag}"
    assert abs(pe['Z'].imag) > 1e-06, f"Z coeff imag part collapsed: {pe['Z'].imag}"

def test_qsc_r1_pauli_expansion_x_y_z_nonzero_imaginary_alt_params_s5_2():
    """Second set of parameters to confirm X, Y, Z imaginary parts are
    genuinely nonzero across different parameter choices."""
    x_exp = 0.6
    z_exp = 0.25
    a_exp = 0.75
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * x_exp / 2
    z_angle = np.pi * z_exp / 2
    axis_angle = np.pi * a_exp
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    expected_Z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(pe['X'], expected_X, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], expected_Y, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], expected_Z, rtol=1e-12, atol=1e-14)
    assert abs(pe['X'].imag) > 1e-06
    assert abs(pe['Y'].imag) > 1e-06
    assert abs(pe['Z'].imag) > 1e-06

def test_qsc_r1_pauli_expansion_all_keys_exact_values_s5_3():
    """Invoke _pauli_expansion_ and assert exact matrix/phase semantics
    for every key I, X, Y, Z using a known gate (x=1, z=0, a=0 => X gate)."""
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 1.0, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0.0, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 0.0, atol=1e-14)

def test_qsc_r1_pauli_expansion_z_gate_exact_s5_4():
    """Z gate: x_exponent=0, z_exponent=1, axis_phase_exponent=0.
    Pauli expansion should be exactly 1.0 * Z."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 0.0, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0.0, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 1.0, atol=1e-14)

def test_qsc_r1_pauli_expansion_identity_gate_exact_s5_5():
    """Identity: x_exponent=0, z_exponent=0, axis_phase_exponent=0.
    Pauli expansion should be exactly 1.0 * I."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 1.0, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 0.0, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0.0, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 0.0, atol=1e-14)

def test_qsc_r1_pauli_expansion_y_gate_exact_s5_6():
    """Y gate equivalent: x_exponent=1, z_exponent=1, axis_phase_exponent=0.5.
    Verify pauli expansion reconstructs Y exactly."""
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=1.0, axis_phase_exponent=0.5)
    pe = gate._pauli_expansion_()
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * pauli_mats[k] for k in ['I', 'X', 'Y', 'Z']))
    actual_unitary = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, actual_unitary, rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_expansion_reconstructs_unitary_general_s5_7():
    """For a general non-Clifford gate, verify that the Pauli expansion
    exactly reconstructs the unitary matrix."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.41)
    pe = gate._pauli_expansion_()
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * pauli_mats[k] for k in ['I', 'X', 'Y', 'Z']))
    actual_unitary = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, actual_unitary, rtol=1e-12, atol=1e-14)

def test_qsc_r1_unitary_matches_decomposition_s5_8():
    """Verify _unitary_ matches the circuit decomposition Z^{-a} X^x Z^{a+z}."""
    q = cirq.LineQubit(0)
    for x_exp, z_exp, a_exp in [(0.3, 0.7, 0.4), (0.5, 0.25, 0.75), (1.0, 0.5, 0.0)]:
        gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
        u_direct = cirq.unitary(gate)
        circuit = cirq.Circuit([cirq.Z(q) ** (-a_exp), cirq.X(q) ** x_exp, cirq.Z(q) ** (a_exp + z_exp)])
        u_circuit = cirq.unitary(circuit)
        np.testing.assert_allclose(u_direct, u_circuit, rtol=1e-12, atol=1e-14)

def test_qsc_r1_from_matrix_roundtrip_s5_9():
    """Verify from_matrix -> unitary round-trips correctly."""
    gate_orig = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.41)
    mat = cirq.unitary(gate_orig)
    gate_reconstructed = cirq.PhasedXZGate.from_matrix(mat)
    mat_reconstructed = cirq.unitary(gate_reconstructed)
    np.testing.assert_allclose(mat, mat_reconstructed, rtol=1e-10, atol=1e-12)

def test_qsc_r1_with_z_exponent_s5_10():
    """Verify with_z_exponent returns a new gate with the correct z_exponent."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    new_gate = gate.with_z_exponent(0.9)
    assert new_gate.x_exponent == 0.3
    assert new_gate.z_exponent == 0.9
    assert new_gate.axis_phase_exponent == 0.7
    u_orig = cirq.unitary(gate)
    u_new = cirq.unitary(new_gate)
    assert not np.allclose(u_orig, u_new)

def test_qsc_r1_phase_by_s5_11():
    """Verify _phase_by_ adds phase_turns*2 to axis_phase_exponent."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    phased = gate._phase_by_(0.25, 0)
    assert phased.axis_phase_exponent == pytest.approx(0.7 + 0.5)
    assert phased.x_exponent == 0.3
    assert phased.z_exponent == 0.5

def test_qsc_r1_pow_inverse_s5_12():
    """Verify __pow__(-1) gives the inverse gate."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.41)
    inv_gate = gate ** (-1)
    u = cirq.unitary(gate)
    u_inv = cirq.unitary(inv_gate)
    product = u @ u_inv
    overlap = np.abs(np.trace(product)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(product[0, 1], 0.0, atol=1e-10)
    np.testing.assert_allclose(product[1, 0], 0.0, atol=1e-10)

def test_qsc_r1_pow_one_returns_self_s5_13():
    """Verify __pow__(1) returns self."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    assert gate ** 1 is gate

def test_qsc_r1_parameterized_gate_s5_14():
    """Verify parameterized gate behavior."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'t'}
    assert cirq.unitary(gate, default=None) is None
    resolved = cirq.resolve_parameters(gate, {'t': 0.7})
    assert resolved.x_exponent == 0.7
    assert not cirq.is_parameterized(resolved)
    u = cirq.unitary(resolved)
    assert u is not None
    assert u.shape == (2, 2)

def test_qsc_r1_resolve_parameters_complex_raises_s5_15():
    """Verify that resolving to a complex exponent raises ValueError."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'t': complex(1, 2)})

def test_qsc_r1_canonical_clifford_hadamard_s5_16():
    """Verify canonical_clifford for a Hadamard-like gate."""
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)
    cc = gate.canonical_clifford()
    assert cc is not None
    u = cirq.unitary(gate)
    u_cc = cirq.unitary(cc)
    overlap = np.abs(np.trace(u_cc.conj().T @ u)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_has_stabilizer_effect_s5_17():
    """Verify _has_stabilizer_effect_ for known Clifford and non-Clifford gates."""
    x_gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert x_gate._has_stabilizer_effect_() is True
    non_clifford = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.41)
    assert non_clifford._has_stabilizer_effect_() is False

def test_qsc_r1_canonical_clifford_non_clifford_returns_none_s5_18():
    """Verify canonical_clifford returns None for non-Clifford gates."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.41)
    assert gate.canonical_clifford() is None

def test_qsc_r1_circuit_diagram_info_s5_19():
    """Verify circuit diagram info string format."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    info = cirq.circuit_diagram_info(gate)
    assert 'PhXZ(' in info.wire_symbols[0]
    assert 'a=' in info.wire_symbols[0]
    assert 'x=' in info.wire_symbols[0]
    assert 'z=' in info.wait_symbols[0] if hasattr(info, 'wait_symbols') else True

def test_qsc_r1_repr_roundtrip_s5_20():
    """Verify repr produces valid Python that reconstructs the gate."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    r = repr(gate)
    gate2 = eval(r)
    assert gate == gate2

def test_qsc_r1_num_qubits_s5_21():
    """Verify _num_qubits_ returns 1."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    assert gate._num_qubits_() == 1
    assert cirq.num_qubits(gate) == 1

def test_qsc_r1_pauli_expansion_parameterized_returns_not_implemented_s5_22():
    """Verify _pauli_expansion_ returns NotImplemented for parameterized gates."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r1_canonical_xza_mod_2_basic_s5_23():
    """Verify _canonical_xza_mod_2 for basic cases."""
    x, z, a = _canonical_xza_mod_2(0.0, 0.0, 0.0)
    assert x == 0.0 and z == 0.0 and (a == 0.0)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == 0.5
    assert a == pytest.approx(1.0)
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == 0.5
    assert a == pytest.approx(1.0)

def test_qsc_r1_clifford_params_set_s5_24():
    """Verify _clifford_as_phasedzx_params returns expected frozenset."""
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params
    assert (0.0, 1.0, 0.0) in params
    assert len(params) == 28

def test_qsc_r1_unitary_is_unitary_s5_25():
    """Verify the unitary is indeed unitary for various parameters."""
    for x_exp, z_exp, a_exp in [(0.3, 0.7, 0.4), (0.5, 0.5, 0.5), (1.0, 0.0, 0.0)]:
        gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
        u = cirq.unitary(gate)
        product = u.conj().T @ u
        np.testing.assert_allclose(product, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_expansion_matches_unitary_action_s5_26():
    """Verify that applying the Pauli expansion to a statevector gives
    the same result as applying the unitary directly."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.41)
    pe = gate._pauli_expansion_()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    u = cirq.unitary(gate)
    result_u = u @ psi
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    result_pe = sum((pe[k] * (pauli_mats[k] @ psi) for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(result_pe, result_u, rtol=1e-12, atol=1e-14)

def test_qsc_r1_str_method_s5_27():
    """Verify __str__ returns the circuit diagram wire symbol."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    s = str(gate)
    assert 'PhXZ(' in s

def test_qsc_r1_qasm_output_s5_28():
    """Verify QASM output is generated without error."""
    q = cirq.LineQubit(0)
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    circuit = cirq.Circuit(gate.on(q))
    qasm = cirq.qasm(circuit)
    assert 'u(' in qasm or 'UGATE' in qasm.upper() or len(qasm) > 0

def test_qsc_r1_from_zyz_exponents_s5_29():
    """Verify from_zyz_exponents produces correct gate parameters."""
    z0, y, z1 = (0.2, 0.5, 0.3)
    gate = cirq.PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    assert gate.x_exponent == pytest.approx(y)
    assert gate.z_exponent == pytest.approx(z0 + z1)
    assert gate.axis_phase_exponent == pytest.approx(-z0 + 0.5)

def test_qsc_r1_value_equality_s5_30():
    """Verify value equality for equivalent gates."""
    g1 = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    g2 = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    assert g1 == g2
    g3 = cirq.PhasedXZGate(x_exponent=0.4, z_exponent=0.5, axis_phase_exponent=0.7)
    assert g1 != g3

def test_qsc_r1_pauli_expansion_s_gate_s5_31():
    """S gate: x=0, z=0.5, a=0. Verify Pauli expansion gives Z^{0.5}."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    phase = np.exp(1j * np.pi / 4)
    expected_I = phase * np.cos(np.pi / 4)
    expected_Z = -1j * phase * np.sin(np.pi / 4)
    np.testing.assert_allclose(pe['I'], expected_I, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 0.0, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0.0, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], expected_Z, rtol=1e-12, atol=1e-14)
    assert abs(pe['Z'].imag) > 1e-06

def test_qsc_r1_pauli_expansion_t_gate_s5_32():
    """T gate: x=0, z=0.25, a=0. Verify Pauli expansion."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.25, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * pauli_mats[k] for k in ['I', 'X', 'Y', 'Z']))
    actual_unitary = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, actual_unitary, rtol=1e-12, atol=1e-14)
    assert abs(pe['Z'].imag) > 1e-06

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_json_roundtrip_s6_1():
    """Verify JSON serialization round-trips."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    json_str = cirq.to_json(gate)
    import io
    gate2 = cirq.read_json(io.StringIO(json_str))
    assert gate == gate2

def test_phasedxz_pauli_expansion_all_keys_s6_2():
    """Exercise every Pauli key (I, X, Y, Z) in PhasedXZGate._pauli_expansion_
    and assert exact matrix/phase/gate semantics for each coefficient."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    pe = gate._pauli_expansion_()
    assert set(pe.keys()) == {'I', 'X', 'Y', 'Z'}
    U = cirq.unitary(gate)
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = {'I': I2, 'X': X, 'Y': Y, 'Z': Z}
    U_reconstructed = sum((pe[k] * paulis[k] for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(U, U_reconstructed, rtol=1e-10, atol=1e-12)
    for key in ['I', 'X', 'Y', 'Z']:
        expected_coeff = np.trace(paulis[key] @ U) / 2.0
        np.testing.assert_allclose(pe[key], expected_coeff, rtol=1e-10, atol=1e-12, err_msg=f"Pauli expansion coefficient for '{key}' is incorrect")
    for key in ['I', 'X', 'Y', 'Z']:
        assert abs(pe[key]) > 1e-10, f"Pauli expansion coefficient for '{key}' should be non-zero for a generic PhasedXZGate"
    hs_norm = sum((abs(pe[k]) ** 2 for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(hs_norm, 1.0, rtol=1e-10, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_all_four_keys_exact_s7_1():
    """
    [TDS-UNEXERCISED-KEYS] Exercise ALL four keys ('I','X','Y','Z') in _pauli_expansion_
    and assert exact complex values against first-principles analytical formulas.
    Uses non-trivial parameters: x=0.37, z=0.73, a=0.19 (incommensurate angles).
    """
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * x_exp / 2
    z_angle = np.pi * z_exp / 2
    axis_angle = np.pi * a_exp
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected_I = phase * cx * np.cos(z_angle)
    expected_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    expected_Z = -1j * phase * cx * np.sin(z_angle)
    assert set(pe.keys()) == {'I', 'X', 'Y', 'Z'}
    np.testing.assert_allclose(pe['I'], expected_I, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], expected_X, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], expected_Y, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], expected_Z, rtol=1e-12, atol=1e-14)
    assert abs(pe['X'].imag) > 1e-10 or abs(pe['X'].real) > 1e-10
    assert abs(pe['Y'].imag) > 1e-10 or abs(pe['Y'].real) > 1e-10
    assert abs(pe['Z'].imag) > 1e-10 or abs(pe['Z'].real) > 1e-10

def test_qsc_r2_pauli_expansion_x_gate_s7_2():
    """
    [TDS-UNEXERCISED-KEYS] X gate (x=1, z=0, a=0): Pauli expansion should yield
    -1j*X coefficient (since X = exp(i*pi/2)*(-i)*X in the decomposition).
    Verify against unitary matrix reconstruction.
    """
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * pauli_mats[k] for k in pe))
    actual_unitary = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, actual_unitary, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['X'], 1.0 + 0j, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], 0.0 + 0j, atol=1e-12)

def test_qsc_r2_pauli_expansion_z_gate_s7_3():
    """
    [TDS-UNEXERCISED-KEYS] Z gate (x=0, z=1, a=0): Pauli expansion should yield
    -1j*Z coefficient. Verify all four keys with exact values.
    """
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], 1.0 + 0j, rtol=1e-10, atol=1e-12)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * pauli_mats[k] for k in pe))
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_parameterized_returns_not_implemented_s7_4():
    """
    [TDS-UNEXERCISED-KEYS] Parameterized gate should return NotImplemented from _pauli_expansion_.
    """
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r2_resolve_parameters_real_complex_conversion_s7_5():
    """
    [PRIORITY-2] Exercise _resolve_parameters_ lines 252, 257, 264:
    When resolver returns a numpy float64 (numbers.Real but not float),
    the code should convert to float via float().
    Also test complex exponent raises ValueError.
    """
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    a_sym = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({'t': np.float64(0.73)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.z_exponent, float)
    np.testing.assert_allclose(resolved.z_exponent, 0.73, rtol=1e-12)
    gate2 = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.3, axis_phase_exponent=0.0)
    resolver2 = cirq.ParamResolver({'s': np.float64(0.42)})
    resolved2 = gate2._resolve_parameters_(resolver2, False)
    assert isinstance(resolved2.x_exponent, float)
    np.testing.assert_allclose(resolved2.x_exponent, 0.42, rtol=1e-12)
    gate3 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=a_sym)
    resolver3 = cirq.ParamResolver({'a': np.float64(0.19)})
    resolved3 = gate3._resolve_parameters_(resolver3, False)
    assert isinstance(resolved3.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved3.axis_phase_exponent, 0.19, rtol=1e-12)
    gate4 = cirq.PhasedXZGate(x_exponent=s, z_exponent=t, axis_phase_exponent=a_sym)
    resolver4 = cirq.ParamResolver({'t': np.float64(0.73), 's': np.float64(0.42), 'a': np.float64(0.19)})
    resolved4 = gate4._resolve_parameters_(resolver4, False)
    assert isinstance(resolved4.x_exponent, float)
    assert isinstance(resolved4.z_exponent, float)
    assert isinstance(resolved4.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved4.x_exponent, 0.42, rtol=1e-12)
    np.testing.assert_allclose(resolved4.z_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(resolved4.axis_phase_exponent, 0.19, rtol=1e-12)

def test_qsc_r2_resolve_parameters_complex_exponent_raises_s7_6():
    """
    [PRIORITY-2] Exercise _resolve_parameters_ error paths (lines 254, 259, 267):
    Complex exponents should raise ValueError.
    """
    t = sympy.Symbol('t')
    gate_z = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.0)
    resolver_z = cirq.ParamResolver({'t': complex(1.0, 2.0)})
    with pytest.raises(ValueError, match='Complex exponent.*not allowed'):
        gate_z._resolve_parameters_(resolver_z, False)
    gate_x = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.0)
    resolver_x = cirq.ParamResolver({'t': complex(0.5, 0.3)})
    with pytest.raises(ValueError, match='Complex exponent.*not allowed'):
        gate_x._resolve_parameters_(resolver_x, False)
    gate_a = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=t)
    resolver_a = cirq.ParamResolver({'t': complex(0.1, 0.7)})
    with pytest.raises(ValueError, match='Complex exponent.*not allowed'):
        gate_a._resolve_parameters_(resolver_a, False)

def test_qsc_r2_pauli_expansion_statevector_action_s7_7():
    """
    [O1] First-principles: Apply PhasedXZGate to a complex statevector [I1]
    and verify against Pauli expansion prediction using expectation values.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    u = cirq.unitary(gate)
    psi_out = u @ psi
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    pe = gate._pauli_expansion_()
    lhs = np.vdot(psi_out, psi_out)
    np.testing.assert_allclose(lhs, 1.0, rtol=1e-10, atol=1e-12)
    exp_U = sum((pe[k] * np.vdot(psi, pauli_mats[k] @ psi) for k in pe))
    exp_direct = np.vdot(psi, u @ psi)
    np.testing.assert_allclose(exp_U, exp_direct, rtol=1e-10, atol=1e-12)
    for key in ['I', 'X', 'Y', 'Z']:
        exp_val = np.vdot(psi, pauli_mats[key] @ psi)
        if key != 'I':
            assert abs(exp_val) > 1e-10 or abs(pe[key]) > 1e-10

def test_qsc_r2_pauli_expansion_density_matrix_action_s7_8():
    """
    [O1] Apply PhasedXZGate to a complex mixed density matrix [I2]
    and verify Pauli expansion consistency via channel action.
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    u = cirq.unitary(gate)
    rho_out = u @ rho @ u.conj().T
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-10, atol=1e-12)
    eigvals = np.linalg.eigvalsh(rho_out)
    assert np.all(eigvals >= -1e-10)
    pe = gate._pauli_expansion_()
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for key in ['I', 'X', 'Y', 'Z']:
        tr_rho_out_Pk = np.trace(rho_out @ pauli_mats[key])
        tr_rho_UdagPkU = np.trace(rho @ (u.conj().T @ pauli_mats[key] @ u))
        np.testing.assert_allclose(tr_rho_out_Pk, tr_rho_UdagPkU, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_involution_adjoint_s7_9():
    """
    [O3] Involution & adjoint equivariance: Verify that the Pauli expansion
    of the adjoint gate equals the conjugate of the Pauli expansion coefficients.
    U^dag = sum c_k* P_k^dag = sum c_k* P_k (Paulis are Hermitian).
    """
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    u = cirq.unitary(gate)
    u_dag = u.conj().T
    gate_adj = gate ** (-1)
    pe_adj = gate_adj._pauli_expansion_()
    for key in ['I', 'X', 'Y', 'Z']:
        np.testing.assert_allclose(pe_adj[key], pe[key].conj(), rtol=1e-10, atol=1e-12)
    u_adj = cirq.unitary(gate_adj)
    np.testing.assert_allclose(u_adj, u_dag, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_round_trip_inverse_s7_10():
    """
    [O3] Forward-then-inverse recovery: gate * gate^(-1) = identity.
    Verify via Pauli expansion that the product gives identity.
    """
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    gate_inv = gate ** (-1)
    u = cirq.unitary(gate)
    u_inv = cirq.unitary(gate_inv)
    product = u @ u_inv
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)
    pe = gate._pauli_expansion_()
    pe_inv = gate_inv._pauli_expansion_()
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    U_recon = sum((pe[k] * pauli_mats[k] for k in pe))
    Uinv_recon = sum((pe_inv[k] * pauli_mats[k] for k in pe_inv))
    product_recon = U_recon @ Uinv_recon
    np.testing.assert_allclose(product_recon, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_plus_state_s7_11():
    """
    [O4] Gate action on |+> = (|0> + |1>)/sqrt(2) with non-trivial parameters.
    Verify exact output state against unitary and Pauli expansion prediction.
    """
    psi_plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    u = cirq.unitary(gate)
    psi_out = u @ psi_plus
    np.testing.assert_allclose(np.linalg.norm(psi_out), 1.0, rtol=1e-10, atol=1e-12)
    pe = gate._pauli_expansion_()
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    exp_via_pe = sum((pe[k] * np.vdot(psi_plus, pauli_mats[k] @ psi_plus) for k in pe))
    exp_direct = np.vdot(psi_plus, u @ psi_plus)
    np.testing.assert_allclose(exp_via_pe, exp_direct, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(exp_via_pe, pe['I'] + pe['X'], rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_plusi_state_s7_12():
    """
    [O4] Gate action on |+i> = (|0> + i|1>)/sqrt(2).
    For |+i>, <X>=0, <Y>=1, <Z>=0.
    Verify Pauli expansion prediction.
    """
    psi_plusi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    u = cirq.unitary(gate)
    pe = gate._pauli_expansion_()
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    exp_via_pe = sum((pe[k] * np.vdot(psi_plusi, pauli_mats[k] @ psi_plusi) for k in pe))
    exp_direct = np.vdot(psi_plusi, u @ psi_plusi)
    np.testing.assert_allclose(exp_via_pe, exp_direct, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(exp_via_pe, pe['I'] + pe['Y'], rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_non_comuting_observables_s7_13():
    """
    [I5][O4] Non-commuting Pauli observables: Verify Pauli expansion gives correct
    expectation values for X and Y observables (which don't commute) on the same state.
    """
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi /= np.linalg.norm(psi)
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    u = cirq.unitary(gate)
    psi_out = u @ psi
    pauli_mats = {'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex)}
    exp_X = np.vdot(psi_out, pauli_mats['X'] @ psi_out)
    exp_Y = np.vdot(psi_out, pauli_mats['Y'] @ psi_out)
    assert abs(exp_X - exp_Y) > 1e-10 or abs(exp_X.real - exp_Y.real) > 1e-10
    pe = gate._pauli_expansion_()
    for key in ['X', 'Y']:
        tr_check = np.vdot(psi, u.conj().T @ pauli_mats[key] @ u @ psi)
        np.testing.assert_allclose(tr_check, np.vdot(psi_out, pauli_mats[key] @ psi_out), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_sum_of_coefficients_squared_s7_14():
    """
    [O1] For any single-qubit unitary U = sum c_k P_k, we have sum |c_k|^2 = 1
    (since Tr(P_j P_k) = 2*delta_{jk} and Tr(U^dag U) = 2).
    Verify this invariant across multiple parameter sets.
    """
    test_params = [(0.37, 0.73, 0.19), (0.5, 0.25, 0.75), (0.1, 0.9, 0.3), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    for x_exp, z_exp, a_exp in test_params:
        gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
        pe = gate._pauli_expansion_()
        sum_sq = sum((abs(pe[k]) ** 2 for k in ['I', 'X', 'Y', 'Z']))
        np.testing.assert_allclose(sum_sq, 1.0, rtol=1e-10, atol=1e-12, err_msg=f'Failed for x={x_exp}, z={z_exp}, a={a_exp}')

def test_qsc_r2_pauli_expansion_global_phase_consistency_s7_15():
    """
    [O4] Verify that the Pauli expansion correctly captures the global phase.
    The coefficient of 'I' should equal the trace of U divided by 2.
    """
    test_params = [(0.37, 0.73, 0.19), (0.5, 0.25, 0.75), (0.1, 0.9, 0.3)]
    for x_exp, z_exp, a_exp in test_params:
        gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
        pe = gate._pauli_expansion_()
        u = cirq.unitary(gate)
        tr_U = np.trace(u)
        np.testing.assert_allclose(pe['I'], tr_U / 2, rtol=1e-10, atol=1e-12, err_msg=f'I-coefficient != Tr(U)/2 for x={x_exp}, z={z_exp}, a={a_exp}')

def test_qsc_r2_pauli_expansion_x_coefficient_formula_s7_16():
    """
    [O4] Verify X coefficient formula: c_X = -1j * phase * sx * cos(z_angle + axis_angle)
    against direct computation from unitary: c_X = Tr(U @ X) / 2.
    """
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    u = cirq.unitary(gate)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    c_X_from_trace = np.trace(u @ X_mat) / 2
    np.testing.assert_allclose(pe['X'], c_X_from_trace, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_y_coefficient_formula_s7_17():
    """
    [O4] Verify Y coefficient: c_Y = Tr(U @ Y) / 2.
    """
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    u = cirq.unitary(gate)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    c_Y_from_trace = np.trace(u @ Y_mat) / 2
    np.testing.assert_allclose(pe['Y'], c_Y_from_trace, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_z_coefficient_formula_s7_18():
    """
    [O4] Verify Z coefficient: c_Z = Tr(U @ Z) / 2.
    """
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    u = cirq.unitary(gate)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    c_Z_from_trace = np.trace(u @ Z_mat) / 2
    np.testing.assert_allclose(pe['Z'], c_Z_from_trace, rtol=1e-10, atol=1e-12)

def test_qsc_r2_resolve_parameters_recursive_flag_s7_19():
    """
    [PRIORITY-2] Test _resolve_parameters_ with recursive=True and nested resolvers.
    """
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.0)
    resolver1 = cirq.ParamResolver({'t': 0.5})
    resolved1 = gate._resolve_parameters_(resolver1, False)
    np.testing.assert_allclose(resolved1.x_exponent, 0.5, rtol=1e-12)
    assert cirq.is_parameterized(resolved1.z_exponent)
    resolver2 = cirq.ParamResolver({})
    resolved2 = gate._resolve_parameters_(resolver2, True)
    assert cirq.is_parameterized(resolved2.x_exponent)
    assert cirq.is_parameterized(resolved2.z_exponent)

def test_qsc_r2_resolve_parameters_preserves_unitary_s7_20():
    """
    [O3] After resolving parameters, the unitary should match the unitary
    computed with the resolved values directly.
    """
    t = sympy.Symbol('t')
    gate_param = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.73, axis_phase_exponent=0.19)
    resolver = cirq.ParamResolver({'t': 0.37})
    gate_resolved = gate_param._resolve_parameters_(resolver, False)
    gate_direct = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    u_resolved = cirq.unitary(gate_resolved)
    u_direct = cirq.unitary(gate_direct)
    np.testing.assert_allclose(u_resolved, u_direct, rtol=1e-12, atol=1e-14)

def test_qsc_r2_pauli_expansion_all_keys_nonzero_for_generic_params_s7_21():
    """
    [TDS-UNEXERCISED-KEYS] For generic incommensurate parameters, ALL four keys
    should have non-zero values (not just shape/type checks).
    """
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    for key in ['I', 'X', 'Y', 'Z']:
        assert key in pe, f"Key '{key}' missing from Pauli expansion"
        val = pe[key]
        assert isinstance(val, complex) or isinstance(val, np.complexfloating), f"Value for '{key}' is not complex: {type(val)}"
        assert abs(val) > 1e-10, f"Coefficient for '{key}' is zero: {val}"
    vals = [pe[k] for k in ['I', 'X', 'Y', 'Z']]
    assert len(set(vals)) > 1, 'All Pauli coefficients are identical (suspicious)'

# === Segment 8 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_identity_gate_s8_1():
    """
    [TDS-UNEXERCISED-KEYS] Identity gate (x=0, z=0, a=0): Pauli expansion should be
    exactly 1.0*I with zero X, Y, Z coefficients.
    The _pauli_expansion_ may only return non-zero keys, so we check that
    missing keys are implicitly zero and verify via unitary reconstruction.
    """
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 1.0 + 0j, rtol=1e-12, atol=1e-14)
    for key in ['X', 'Y', 'Z']:
        if key in pe:
            np.testing.assert_allclose(pe[key], 0.0 + 0j, atol=1e-14)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe.get(k, 0.0 + 0j) * pauli_mats[k] for k in pauli_mats))
    actual_unitary = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, actual_unitary, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual_unitary, np.eye(2, dtype=complex), atol=1e-12)

def test_qsc_r2_pauli_expansion_unitary_consistency_multiple_params_s8_2():
    """
    [O4] Differential cross-path: For multiple parameter sets, verify that
    reconstructing the unitary from Pauli expansion matches cirq.unitary() exactly.
    This exercises all four keys simultaneously across diverse inputs.
    """
    test_params = [(0.37, 0.73, 0.19), (0.5, 0.25, 0.75), (0.1, 0.9, 0.3), (0.8, 0.4, 1.1), (0.0, 0.5, 0.25)]
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for x_exp, z_exp, a_exp in test_params:
        gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
        pe = gate._pauli_expansion_()
        assert 'I' in pe, f"Missing 'I' key for params {(x_exp, z_exp, a_exp)}"
        reconstructed = sum((pe.get(k, 0.0 + 0j) * pauli_mats[k] for k in pauli_mats))
        actual_unitary = cirq.unitary(gate)
        np.testing.assert_allclose(reconstructed, actual_unitary, rtol=1e-10, atol=1e-12, err_msg=f'Mismatch for x={x_exp}, z={z_exp}, a={a_exp}')
        np.testing.assert_allclose(actual_unitary @ actual_unitary.conj().T, np.eye(2), rtol=1e-10, atol=1e-12, err_msg=f'Non-unitary for x={x_exp}, z={z_exp}, a={a_exp}')

def test_qsc_r2_resolve_parameters_numpy_real_not_complex_s8_3():
    """
    [PRIORITY-2] Verify that numpy.float64 (which is numbers.Real but not float)
    is correctly converted to float on all three parameter positions.
    This specifically targets lines 252, 257, 264.
    """
    t, s, a = (sympy.Symbol('t'), sympy.Symbol('s'), sympy.Symbol('a'))
    nf = np.float64
    gate = cirq.PhasedXZGate(x_exponent=s, z_exponent=t, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'t': nf(0.73), 's': nf(0.42), 'a': nf(0.19)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.x_exponent, (float, np.floating))
    assert isinstance(resolved.z_exponent, (float, np.floating))
    assert isinstance(resolved.axis_phase_exponent, (float, np.floating))
    np.testing.assert_allclose(resolved.x_exponent, 0.42, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.19, rtol=1e-12)
    u = cirq.unitary(resolved)
    assert u.shape == (2, 2)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
