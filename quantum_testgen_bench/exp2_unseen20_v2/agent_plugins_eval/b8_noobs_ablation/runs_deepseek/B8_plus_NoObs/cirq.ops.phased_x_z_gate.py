# === Segment 0 ===
"""Deterministic, self-contained pytest suite for cirq.ops.phased_x_z_gate.

Only imports the real installed ``cirq.ops.phased_x_z_gate`` module (never the
read-only reference copy shipped alongside these tests).
"""
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz

def make(x=0.0, z=0.0, a=0.0):
    return cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)

def expected_unitary(x, z, a):
    """Independent implementation of the documented closed-form matrix."""
    x = float(x)
    z = float(z)
    a = float(a)
    return np.array([[np.exp(1j * np.pi * x / 2) * np.cos(np.pi * x / 2), -1j * np.exp(1j * np.pi * (x / 2 - a)) * np.sin(np.pi * x / 2)], [-1j * np.exp(1j * np.pi * (x / 2 + z + a)) * np.sin(np.pi * x / 2), np.exp(1j * np.pi * (x / 2 + z)) * np.cos(np.pi * x / 2)]])
PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def test_construction_and_properties_s0_1():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.1
    assert isinstance(g, cirq.Gate)
    assert isinstance(g, cirq.PhasedXZGate)
    assert pxz.PhasedXZGate is cirq.PhasedXZGate

def test_construction_is_keyword_only_s0_2():
    with pytest.raises(TypeError):
        cirq.PhasedXZGate(0.5, 0.25, 0.1)

def test_properties_are_read_only_s0_3():
    g = make(0.5, 0.25, 0.1)
    with pytest.raises(AttributeError):
        g.x_exponent = 0.2

def test_num_qubits_s0_4():
    g = make(0.5, 0.25, 0.1)
    assert g._num_qubits_() == 1
    assert cirq.num_qubits(g) == 1

def test_periodic_equality_s0_5():
    assert make(0.5, 0.5, 0.5) == make(0.5, 0.5, 0.5)
    assert make(0.5, 0.5, 0.5) == make(0.5, 2.5, 0.5)
    assert make(0.5, 0.0, 0.0) == make(0.5, 0.0, 2.0)
    assert make(-0.5, 0.0, 0.0) == make(0.5, 0.0, 1.0)
    assert make(1.5, 0.0, 0.0) == make(0.5, 0.0, 1.0)

def test_x_zero_makes_axis_phase_irrelevant_s0_6():
    assert make(0.0, 0.25, 0.3) == make(0.0, 0.25, 1.7)
    assert make(0.0, 0.25, 0.0) == make(0.0, 0.25, 2.0)

def test_inequality_and_hash_s0_7():
    a = make(0.5, 0.5, 0.5)
    b = make(0.5, 0.5, 0.4)
    assert a != b
    assert a != cirq.X
    assert hash(make(0.5, 0.5, 0.5)) == hash(make(0.5, 2.5, 0.5))
    assert hash(a) == hash(make(0.5, 0.5, 0.5))

def test_approximate_equality_s0_8():
    assert cirq.approx_eq(make(0.5, 0.5, 0.5), make(0.5 + 1e-09, 0.5, 0.5), atol=1e-06)
    assert not cirq.approx_eq(make(0.5, 0.5, 0.5), make(0.5 + 0.001, 0.5, 0.5), atol=1e-06)

def test_value_equality_values_parameterized_vs_not_s0_9():
    s = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=s, axis_phase_exponent=s)
    assert gp._value_equality_values_() == (s, s, s)
    g = make(0.5, 0.5, 0.5)
    vals = g._value_equality_values_()
    assert len(vals) == 3
    assert all((isinstance(v, cirq.PeriodicValue) for v in vals))

@pytest.mark.parametrize('x,z,a', [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.5), (0.3, 0.7, -0.4), (1.25, 0.5, 0.75), (1.5, 0.25, 0.1), (-0.5, 0.3, 0.9)])
def test_unitary_matches_documented_formula_s0_10(x, z, a):
    g = make(x, z, a)
    np.testing.assert_allclose(cirq.unitary(g), expected_unitary(x, z, a), atol=1e-12)

def test_unitary_identity_and_x_s0_11():
    np.testing.assert_allclose(cirq.unitary(make(0.0, 0.0, 0.0)), np.eye(2), atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(make(1.0, 0.0, 0.0)), PAULIS['X'], atol=1e-12)

def test_unitary_half_integer_exponents_are_exact_s0_12():
    np.testing.assert_allclose(cirq.unitary(make(0.5, 0.0, 0.0)), np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]]), atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(make(1.5, 0.0, 0.0)), np.array([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]]), atol=1e-12)

def test_unitary_is_unitary_matrix_s0_13():
    g = make(0.37, 0.62, -0.21)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-12)

def test_has_unitary_flag_s0_14():
    assert cirq.has_unitary(make(0.5, 0.5, 0.5))
    assert make(0.5, 0.5, 0.5)._has_unitary_() is True
    gp = cirq.PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert gp._has_unitary_() is False
    assert not cirq.has_unitary(gp)
    assert gp._unitary_() is None

def test_from_zyz_exponents_matches_rz_ry_rz_s0_15():
    z0, y, z1 = (0.3, 0.8, -0.2)
    g = cirq.PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q) ** z0, cirq.Y(q) ** y, cirq.Z(q) ** z1)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(circuit), atol=1e-10)
    assert g == cirq.PhasedXZGate(axis_phase_exponent=-z0 + 0.5, x_exponent=y, z_exponent=z0 + z1)

def test_from_zyz_angles_matches_exponents_and_radians_s0_16():
    z0_rad, y_rad, z1_rad = (0.9, 2.1, -1.2)
    g_ang = cirq.PhasedXZGate.from_zyz_angles(z0_rad, y_rad, z1_rad)
    g_exp = cirq.PhasedXZGate.from_zyz_exponents(z0=z0_rad / np.pi, y=y_rad / np.pi, z1=z1_rad / np.pi)
    assert g_ang == g_exp
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.rz(z0_rad)(q), cirq.ry(y_rad)(q), cirq.rz(z1_rad)(q))
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g_ang), cirq.unitary(circuit), atol=1e-10)

def test_from_matrix_roundtrip_s0_17():
    for x, z, a in [(0.5, 0.5, 0.5), (1.0, 0.0, 0.0), (0.3, 0.7, -0.4)]:
        g = make(x, z, a)
        recovered = cirq.PhasedXZGate.from_matrix(cirq.unitary(g))
        assert cirq.approx_eq(recovered, g, atol=1e-09)

def test_from_matrix_known_operators_s0_18():
    q = cirq.LineQubit(0)
    for gate in [cirq.H, cirq.X ** 0.5, cirq.Y ** 0.25, cirq.Z ** 0.5]:
        mat = cirq.unitary(gate)
        recovered = cirq.PhasedXZGate.from_matrix(mat)
        assert cirq.allclose_up_to_global_phase(cirq.unitary(recovered), mat, atol=1e-09)

def test_from_matrix_returns_canonical_s0_19():
    g = make(0.5, 0.5, 0.5)
    recovered = cirq.PhasedXZGate.from_matrix(cirq.unitary(g))
    assert recovered == recovered._canonical()

def test_with_z_exponent_s0_20():
    g = make(0.4, 0.1, 0.2)
    g2 = g.with_z_exponent(0.9)
    assert g2.z_exponent == 0.9
    assert g2.x_exponent == 0.4
    assert g2.axis_phase_exponent == 0.2
    assert g.z_exponent == 0.1

def test_pow_one_returns_self_s0_21():
    g = make(0.4, 0.1, 0.2)
    assert g ** 1 is g

def test_pow_minus_one_is_inverse_s0_22():
    g = make(0.4, 0.1, 0.2)
    inv = g ** (-1)
    assert isinstance(inv, cirq.PhasedXZGate)
    assert inv.x_exponent == -0.4
    assert inv.z_exponent == -0.1
    assert inv.axis_phase_exponent == 0.2 + 0.1
    np.testing.assert_allclose(cirq.unitary(inv), cirq.unitary(g).conj().T, atol=1e-10)

def test_pow_unsupported_exponent_s0_23():
    g = make(0.4, 0.1, 0.2)
    assert g.__pow__(2) is NotImplemented
    with pytest.raises(TypeError):
        g ** 2

def test_phase_by_s0_24():
    g = make(0.4, 0.1, 0.2)
    phased = g._phase_by_(0.25, 0)
    assert phased == make(0.4, 0.1, 0.2 + 0.25 * 2)
    assert phased.axis_phase_exponent == pytest.approx(0.7)

def test_phase_by_wrong_qubit_asserts_s0_25():
    g = make(0.4, 0.1, 0.2)
    with pytest.raises(AssertionError):
        g._phase_by_(0.25, 1)

def test_decompose_structure_s0_26():
    g = make(0.4, 0.1, 0.2)
    q = cirq.LineQubit(0)
    ops_list = list(g._decompose_([q]))
    assert len(ops_list) == 3
    z_minus_a, x_op, z_op = ops_list
    assert z_minus_a == cirq.Z(q) ** (-0.2)
    assert x_op == cirq.X(q) ** 0.4
    assert z_op == cirq.Z(q) ** (0.2 + 0.1)

def test_decompose_matches_unitary_s0_27():
    g = make(0.4, 0.1, 0.2)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g._decompose_([q]))
    np.testing.assert_allclose(cirq.unitary(circuit), cirq.unitary(g), atol=1e-10)

def test_is_parameterized_and_names_s0_28():
    s = sympy.Symbol('s')
    t = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=t, axis_phase_exponent=0.0)
    assert gp._is_parameterized_() is True
    assert cirq.is_parameterized(gp)
    assert gp._parameter_names_() == {'s', 't'}
    assert not cirq.is_parameterized(make(0.5, 0.5, 0.5))

def test_resolve_parameters_s0_29():
    s = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=s, axis_phase_exponent=0.0)
    resolved = gp._resolve_parameters_(cirq.ParamResolver({'t': 0.3}), False)
    assert resolved == make(0.3, 0.3, 0.0)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)

def test_resolve_parameters_converts_real_to_float_s0_30():
    s = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    resolved = gp._resolve_parameters_(cirq.ParamResolver({'t': 2}), False)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 2.0

def test_resolve_parameters_rejects_complex_s0_31():
    s = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    with pytest.raises(ValueError, match='Complex exponent'):
        gp._resolve_parameters_(cirq.ParamResolver({'t': 1 + 2j}), False)

def test_resolve_parameters_partial_stays_parameterized_s0_32():
    s = sympy.Symbol('t')
    u = sympy.Symbol('u')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=u, axis_phase_exponent=0.0)
    resolved = gp._resolve_parameters_(cirq.ParamResolver({'t': 0.3}), False)
    assert resolved.x_exponent == 0.3
    assert resolved.z_exponent == u
    assert cirq.is_parameterized(resolved)

@pytest.mark.parametrize('x,z,a', [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.5), (1.0, 0.0, 0.0), (1.0, 0.0, 0.25), (0.0, 0.5, 0.0)])
def test_has_stabilizer_effect_cliffords_s0_33(x, z, a):
    g = make(x, z, a)
    assert g._has_stabilizer_effect_() is True
    assert g.canonical_clifford() is not None

@pytest.mark.parametrize('x,z,a', [(0.3, 0.0, 0.0), (0.5, 0.25, 0.5), (0.25, 0.0, 0.0)])
def test_has_stabilizer_effect_non_cliffords_s0_34(x, z, a):
    g = make(x, z, a)
    assert g._has_stabilizer_effect_() is False
    assert g.canonical_clifford() is None

def test_has_stabilizer_effect_false_when_parameterized_s0_35():
    gp = cirq.PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert gp._has_stabilizer_effect_() is False

def test_canonical_clifford_returns_self_when_canonical_s0_36():
    g = make(0.5, 0.5, 0.5)
    assert g.canonical_clifford() is g

def test_canonical_clifford_rounds_small_errors_s0_37():
    g = make(0.5 + 1e-09, 0.5, 0.5)
    assert g._has_stabilizer_effect_() is True
    c = g.canonical_clifford()
    assert c is not g
    assert c == make(0.5, 0.5, 0.5)

@pytest.mark.parametrize('inp,out', [((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), ((1.0, 0.5, 0.0), (1.0, 0.0, 0.25)), ((-0.5, 0.3, 0.1), (0.5, 0.3, 1.1)), ((0.0, 5.0, 7.0), (0.0, 1.0, 0.0)), ((1.5, 0.0, 0.0), (0.5, 0.0, 1.0)), ((3.0, 0.0, 0.0), (1.0, 0.0, 0.0))])
def test_canonical_xza_mod_2_s0_38(inp, out):
    assert pxz._canonical_xza_mod_2(*inp) == pytest.approx(out)

def test_clifford_params_frozenset_and_cache_s0_39():
    params = pxz._clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28
    assert pxz._clifford_as_phasedzx_params() is params
    assert (0.5, 0.5, 0.5) in params
    assert (0.3, 0.3, 0.3) not in params

def test_repr_is_eval_roundtrippable_s0_40():
    g = make(0.5, 0.25, 0.1)
    text = repr(g)
    assert text == 'cirq.PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.5, z_exponent=0.25)'
    assert eval(text, {'cirq': cirq}) == g

def test_repr_with_symbols_s0_41():
    t = sympy.Symbol('t')
    g = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert eval(repr(g), {'cirq': cirq, 'sympy': sympy, 't': t}) == g

def test_str_matches_diagram_symbol_s0_42():
    g = make(0.5, 0.25, 0.1)
    assert str(g) == cirq.circuit_diagram_info(g).wire_symbols[0]
    assert str(g) == 'PhXZ(a=0.1,x=0.5,z=0.25)'

def test_circuit_diagram_info_s0_43():
    g = make(0.5, 0.25, 0.1)
    info = g._circuit_diagram_info_(cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT)
    assert info == 'PhXZ(a=0.1,x=0.5,z=0.25)'

def test_json_dict_keys_and_roundtrip_s0_44():
    g = make(0.5, 0.25, 0.1)
    d = g._json_dict_()
    assert set(d) == {'axis_phase_exponent', 'x_exponent', 'z_exponent'}
    assert d['x_exponent'] == 0.5
    text = cirq.to_json(g)
    assert cirq.read_json(json_text=text) == g

def test_qasm_s0_45():
    g = make(0.5, 0.25, 0.1)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(qubit_id_map={q: 'q0'})
    out = g._qasm_(args, (q,))
    assert isinstance(out, str)
    assert out.startswith('u3(')
    assert 'q0' in out

@pytest.mark.parametrize('x,z,a', [(0.5, 0.0, 0.0), (0.3, 0.7, -0.4), (1.0, 0.0, 0.0)])
def test_pauli_expansion_reconstructs_unitary_s0_46(x, z, a):
    g = make(x, z, a)
    pe = g._pauli_expansion_()
    assert set(pe.keys()) <= {'I', 'X', 'Y', 'Z'}
    mat = sum((pe[k] * PAULIS[k] for k in pe.keys()))
    np.testing.assert_allclose(mat, cirq.unitary(g), atol=1e-12)

def test_pauli_expansion_not_implemented_when_parameterized_s0_47():
    gp = cirq.PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert gp._pauli_expansion_() is NotImplemented

def test_canonical_ranges_s0_48():
    c = make(0.3, 0.7, 0.9)._canonical()
    assert 0.0 <= c.x_exponent <= 1.0
    assert -1.0 < c.z_exponent <= 1.0
    assert -1.0 < c.axis_phase_exponent <= 1.0
    c2 = make(-0.3, 0.0, 0.0)._canonical()
    assert c2.x_exponent == pytest.approx(0.3)
    g = make(2.5, 3.1, -4.2)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(g._canonical()), atol=1e-09)

def test_canonical_skips_sympy_but_canonicalizes_numbers_s0_49():
    s = sympy.Symbol('t')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.1)
    c = g._canonical()
    assert c.x_exponent == s
    assert c.z_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(0.1)

def test_canonical_is_idempotent_s0_50():
    for x, z, a in [(0.3, 0.7, 0.9), (2.5, 3.1, -4.2), (-0.3, 0.0, 0.0)]:
        c = make(x, z, a)._canonical()
        assert c._canonical() == c

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_resolve_parameters_rejects_complex_all_fields_s0_51(field):
    s = sympy.Symbol('t')
    kwargs = dict(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    kwargs[field] = s
    g = cirq.PhasedXZGate(**kwargs)
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(cirq.ParamResolver({'t': 1 + 2j}), False)

def test_double_inverse_is_approximately_identity_map_s0_52():
    g = make(0.4, 0.1, 0.2)
    back = (g ** (-1)) ** (-1)
    assert cirq.approx_eq(back, g, atol=1e-09)
    np.testing.assert_allclose(cirq.unitary(back), cirq.unitary(g), atol=1e-12)

def test_pow_protocol_matches_operator_s0_53():
    g = make(0.4, 0.1, 0.2)
    assert cirq.pow(g, -1) == g ** (-1)
    assert cirq.pow(g, 1) == g

def test_canonical_clifford_for_noncanonical_input_s0_54():
    g = make(1.0, 0.5, 0.0)
    assert g._has_stabilizer_effect_() is True
    c = g.canonical_clifford()
    assert c == make(1.0, 0.0, 0.25)
    assert pxz._canonical_xza_mod_2(1.0, 0.0, 0.25) in pxz._clifford_as_phasedzx_params()

def test_stabilizer_tolerance_boundary_s0_55():
    assert make(0.5 + 1e-09, 0.5, 0.5)._has_stabilizer_effect_() is True
    assert make(0.5 + 1e-06, 0.5, 0.5)._has_stabilizer_effect_() is False
    assert make(0.5 + 1e-06, 0.5, 0.5).canonical_clifford() is None

def test_negative_half_integer_exactness_s0_56():
    np.testing.assert_allclose(cirq.unitary(make(-0.5, 0.0, 0.0)), np.array([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]]), atol=1e-12)

def test_identity_string_s0_57():
    assert str(make(0.0, 0.0, 0.0)) == 'PhXZ(a=0,x=0,z=0)'

def test_decompose_gate_types_s0_58():
    g = make(0.4, 0.1, 0.2)
    q = cirq.LineQubit(0)
    z0, x1, z2 = list(g._decompose_([q]))
    assert isinstance(z0.gate, cirq.ZPowGate)
    assert isinstance(x1.gate, cirq.XPowGate)
    assert isinstance(z2.gate, cirq.ZPowGate)

def test_gate_usable_in_circuit_and_unitary_consistent_s0_59():
    g = make(0.37, 0.62, -0.21)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g(q))
    np.testing.assert_allclose(cirq.unitary(circuit), cirq.unitary(g), atol=1e-12)
    assert 'PhXZ(' in str(circuit)

def test_zyz_roundtrip_for_many_fixed_gates_s0_60():
    for x, z, a in [(0.5, 0.5, 0.5), (0.3, 0.7, -0.4), (1.25, 0.5, 0.75)]:
        g = make(x, z, a)
        u = cirq.unitary(g)
        recovered = cirq.PhasedXZGate.from_matrix(u)
        z0, y, z1 = cirq.deconstruct_single_qubit_matrix_into_angles(u)
        g2 = cirq.PhasedXZGate.from_zyz_angles(z0, y, z1)
        assert cirq.allclose_up_to_global_phase(cirq.unitary(g2), cirq.unitary(recovered), atol=1e-09)

def test_json_roundtrip_with_symbol_s0_61():
    t = sympy.Symbol('t')
    g = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    back = cirq.read_json(json_text=cirq.to_json(g))
    assert back == g

def test_qasm_consistent_with_circuit_qasm_s0_62():
    g = make(0.5, 0.25, 0.1)
    q = cirq.LineQubit(0)
    direct = g._qasm_(cirq.QasmArgs(qubit_id_map={q: 'q0'}), (q,))
    circuit_qasm = cirq.qasm(cirq.Circuit(g(q)))
    u3_direct = direct.split(' ')[0]
    assert u3_direct in circuit_qasm

def test_pauli_expansion_protocol_s0_63():
    g = make(0.3, 0.7, -0.4)
    pe = cirq.pauli_expansion(g)
    assert set(pe.keys()) <= {'I', 'X', 'Y', 'Z'}
    mat = sum((pe[k] * PAULIS[k] for k in pe.keys()))
    np.testing.assert_allclose(mat, cirq.unitary(g), atol=1e-12)

def test_full_turn_x_zeroes_axis_phase_s0_64():
    assert make(2.0, 0.5, 0.3) == make(0.0, 0.5, 0.0)
    assert make(-2.0, 0.5, 0.3) == make(0.0, 0.5, 0.0)

def test_hashable_in_collections_s0_65():
    gates = {make(0.5, 0.5, 0.5), make(0.5, 0.5, 0.5), make(0.3, 0.0, 0.0)}
    assert len(gates) == 2
    d = {make(0.5, 0.5, 0.5): 'a'}
    assert d[make(0.5, 2.5, 0.5)] == 'a'

def test_equality_reflexive_and_unrelated_s0_66():
    g = make(0.5, 0.5, 0.5)
    assert g == g
    assert not g != g
    assert g != object()
    assert g != 'not a gate'

# === Segment 1 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz

def _ref_unitary(x, z, a):
    """First-principles reference: Z^{-a} X^x Z^{a} Z^z (time order)."""
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        c = np.cos(np.pi * t / 2)
        s = np.sin(np.pi * t / 2)
        return np.exp(1j * np.pi * t / 2) * (c * np.eye(2) - 1j * s * X)
    return zpow(-a) @ xpow(x) @ zpow(a + z)

def _pauli_matrices():
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {'I': I, 'X': X, 'Y': Y, 'Z': Z}

def test_qsc_noobs_r1_pow_inverse_roundtrip_s1_1():
    q = cirq.LineQubit(0)
    for x, z, a in ((0.37, 0.73, 0.19), (1.13, -0.41, 0.87), (0.5, 0.25, 0.125)):
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        g_inv = g ** (-1)
        u = cirq.unitary(g)
        u_inv = cirq.unitary(g_inv)
        np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-06, atol=1e-07)
        circuit = cirq.Circuit([g.on(q), g_inv.on(q)])
        np.testing.assert_allclose(cirq.unitary(circuit), np.eye(2), rtol=1e-06, atol=1e-07)
        assert g ** 1 is g
        assert g.__pow__(0.5) is NotImplemented

def test_qsc_noobs_r1_from_matrix_roundtrip_s1_2():
    rng = np.random.default_rng(42)
    for _ in range(5):
        Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Q, R = np.linalg.qr(Z)
        ph = np.diag(R) / np.abs(np.diag(R))
        U = Q * ph
        g = cirq.PhasedXZGate.from_matrix(U)
        u_rec = cirq.unitary(g)
        overlap = abs(np.trace(U.conj().T @ u_rec)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
        assert 0.0 <= g.x_exponent <= 1.0 + 1e-09
        assert -1.0 - 1e-09 <= g.z_exponent <= 1.0 + 1e-09
        assert -1.0 - 1e-09 <= g.axis_phase_exponent <= 1.0 + 1e-09

def test_qsc_noobs_r1_pauli_expansion_parameterized_returns_notimplemented_s1_3():
    g = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert g._pauli_expansion_() is NotImplemented

def test_qsc_noobs_r1_resolve_complex_exponent_raises_s1_4():
    x = sympy.Symbol('x')
    g = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.25)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'x': 0.5 + 0.5j})
    z = sympy.Symbol('z')
    g2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=z, axis_phase_exponent=0.25)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g2, {'z': 1j})
    a = sympy.Symbol('a')
    g3 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g3, {'a': 0.25 - 0.75j})

def test_qsc_noobs_r1_resolve_integer_exponents_become_float_s1_5():
    x, z, a = sympy.symbols('x z a')
    g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolved = cirq.resolve_parameters(g, {'x': 1, 'z': 0, 'a': 2})
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    np.testing.assert_allclose(cirq.unitary(resolved), _ref_unitary(1.0, 0.0, 2.0), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_clifford_classification_and_canonical_s1_6():
    clifford_params = pxz._clifford_as_phasedzx_params()
    assert len(clifford_params) == 28
    for x, z, a in clifford_params:
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert g._has_stabilizer_effect_()
        c = g.canonical_clifford()
        assert c is not None
        overlap = abs(np.trace(cirq.unitary(g).conj().T @ cirq.unitary(c))) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    g_nc = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not g_nc._has_stabilizer_effect_()
    assert g_nc.canonical_clifford() is None
    g_p = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert not g_p._has_stabilizer_effect_()
    assert g_p.canonical_clifford() is None

def test_qsc_noobs_r1_clifford_near_rounding_canonicalizes_s1_7():
    g = cirq.PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.5 - 1e-10, axis_phase_exponent=1e-10)
    assert g._has_stabilizer_effect_()
    c = g.canonical_clifford()
    assert c is not None
    assert c.x_exponent == 0.5
    assert c.z_exponent == 0.5
    assert c.axis_phase_exponent == 0.0

def test_qsc_noobs_r1_canonical_xza_mod_2_s1_8():
    x, z, a = pxz._canonical_xza_mod_2(-0.5, 0.25, 0.1)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.1)
    assert z == pytest.approx(0.25)
    x, z, a = pxz._canonical_xza_mod_2(0.0, 0.5, 0.7)
    assert x == 0.0
    assert a == 0.0
    assert z == pytest.approx(0.5)
    x, z, a = pxz._canonical_xza_mod_2(1.5, 0.25, 0.1)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.1)
    x, z, a = pxz._canonical_xza_mod_2(1.0, 0.5, 0.1)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.35)

def test_qsc_noobs_r1_repr_str_diagram_json_s1_9():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    r = repr(g)
    assert 'cirq.PhasedXZGate(' in r
    assert 'x_exponent=0.37' in r
    assert 'z_exponent=0.73' in r
    assert 'axis_phase_exponent=0.19' in r
    g_eval = eval(r, {'cirq': cirq})
    assert g_eval == g
    s = str(g)
    assert s.startswith('PhXZ(')
    assert 'a=0.19' in s
    assert 'x=0.37' in s
    assert 'z=0.73' in s
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols[0] == s
    d = g._json_dict_()
    assert d['x_exponent'] == 0.37
    assert d['z_exponent'] == 0.73
    assert d['axis_phase_exponent'] == 0.19
    g_json = cirq.read_json(json_text=cirq.to_json(g))
    assert g_json == g

def test_qsc_noobs_r1_num_qubits_and_has_unitary_s1_10():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert cirq.num_qubits(g) == 1
    assert cirq.has_unitary(g)
    g_p = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert cirq.num_qubits(g_p) == 1
    assert not cirq.has_unitary(g_p)

def test_qsc_noobs_r1_circuit_action_on_complex_statevector_s1_11():
    q = cirq.LineQubit(0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    circuit = cirq.Circuit(g.on(q))
    result = circuit.final_state_vector(initial_state=psi)
    expected = cirq.unitary(g) @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_two_qubit_asymmetric_circuit_s1_12():
    q0, q1 = cirq.LineQubit.range(2)
    g0 = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g1 = cirq.PhasedXZGate(x_exponent=1.13, z_exponent=-0.41, axis_phase_exponent=0.87)
    circuit = cirq.Circuit(g0.on(q0), cirq.CNOT(q0, q1), g1.on(q1))
    u = cirq.unitary(circuit)
    u0 = cirq.unitary(g0)
    u1 = cirq.unitary(g1)
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    ref = np.kron(np.eye(2), u1) @ cnot @ np.kron(u0, np.eye(2))
    np.testing.assert_allclose(u, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert not np.allclose(swap @ u @ swap, u, atol=0.001)

def test_qsc_noobs_r1_adjoint_equivariance_s1_13():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    u = cirq.unitary(g)
    g_inv = g ** (-1)
    np.testing.assert_allclose(cirq.unitary(g_inv), u.conj().T, rtol=1e-06, atol=1e-07)
    g_conj = cirq.PhasedXZGate(x_exponent=-0.37, z_exponent=-0.73, axis_phase_exponent=-0.19)
    np.testing.assert_allclose(cirq.unitary(g_conj), u.conj(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_transfer_s1_14():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    u = cirq.unitary(g)
    paulis = _pauli_matrices()
    T = np.zeros((4, 4), dtype=complex)
    keys = ['I', 'X', 'Y', 'Z']
    for i, ki in enumerate(keys):
        for j, kj in enumerate(keys):
            T[i, j] = np.real(np.trace(u.conj().T @ paulis[ki] @ u @ paulis[kj])) / 2.0
    np.testing.assert_allclose(T @ T.T, np.eye(4), rtol=1e-06, atol=1e-07)
    det = np.linalg.det(T[1:, 1:])
    np.testing.assert_allclose(det, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz

def _ref_unitary_s2(x, z, a):
    """Independent first-principles reference for Z^{-a} X^x Z^{a+z} (time order)."""
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        c = np.cos(np.pi * t / 2)
        s = np.sin(np.pi * t / 2)
        return c * np.eye(2, dtype=complex) + 1j * s * X
    return zpow(-a) @ xpow(x) @ zpow(a + z)

def _pauli_expansion_from_matrix(u):
    """Return dict of Pauli coefficients (I, X, Y, Z) for a 2x2 matrix."""
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {'I': np.trace(I @ u) / 2, 'X': np.trace(X @ u) / 2, 'Y': np.trace(Y @ u) / 2, 'Z': np.trace(Z @ u) / 2}

def test_qsc_noobs_r2_unitary_zero_x_is_pure_z_s2_1():
    for z in (0.0, 0.25, 0.5, 1.0, -0.37):
        g = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=z, axis_phase_exponent=0.73)
        u = cirq.unitary(g)
        np.testing.assert_allclose(u[0, 1], 0.0, atol=1e-09)
        np.testing.assert_allclose(u[1, 0], 0.0, atol=1e-09)
        ratio = u[1, 1] / u[0, 0]
        np.testing.assert_allclose(ratio, np.exp(1j * np.pi * z), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_expansion_matches_matrix_s2_2():
    rng = np.random.default_rng(11)
    for _ in range(6):
        x = float(rng.uniform(-2.0, 2.0))
        z = float(rng.uniform(-2.0, 2.0))
        a = float(rng.uniform(-2.0, 2.0))
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        pe = g._pauli_expansion_()
        u = cirq.unitary(g)
        ref = _pauli_expansion_from_matrix(u)
        for k in ('I', 'X', 'Y', 'Z'):
            np.testing.assert_allclose(pe[k], ref[k], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_expansion_parameterized_returns_notimplemented_s2_3():
    g = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert g._pauli_expansion_() is NotImplemented

def test_qsc_noobs_r2_canonical_preserves_unitary_s2_4():
    rng = np.random.default_rng(23)
    for _ in range(10):
        x = float(rng.uniform(-4.0, 4.0))
        z = float(rng.uniform(-4.0, 4.0))
        a = float(rng.uniform(-4.0, 4.0))
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = g._canonical()
        u1 = cirq.unitary(g)
        u2 = cirq.unitary(c)
        overlap = abs(np.trace(u1.conj().T @ u2)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
        assert 0.0 <= c.x_exponent <= 1.0 + 1e-09
        assert -1.0 - 1e-09 <= c.z_exponent <= 1.0 + 1e-09
        assert -1.0 - 1e-09 <= c.axis_phase_exponent <= 1.0 + 1e-09

def test_qsc_noobs_r2_canonical_zero_x_clears_axis_phase_s2_5():
    g = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.37, axis_phase_exponent=0.73)
    c = g._canonical()
    assert c.x_exponent == 0.0
    assert c.axis_phase_exponent == 0.0
    np.testing.assert_allclose(c.z_exponent, 0.37, atol=1e-09)

def test_qsc_noobs_r2_canonical_x_one_absorbs_z_s2_6():
    g = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.25)
    c = g._canonical()
    assert c.x_exponent == 1.0
    assert c.z_exponent == 0.0
    np.testing.assert_allclose(c.axis_phase_exponent, 0.25 + 0.25, atol=1e-09)

def test_qsc_noobs_r2_canonical_negative_x_flips_axis_s2_7():
    g = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    np.testing.assert_allclose(c.x_exponent, 0.5, atol=1e-09)
    np.testing.assert_allclose(c.axis_phase_exponent, 1.0, atol=1e-09)

def test_qsc_noobs_r2_canonical_x_greater_than_one_s2_8():
    g = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    np.testing.assert_allclose(c.x_exponent, 0.5, atol=1e-09)
    np.testing.assert_allclose(c.axis_phase_exponent, 1.0, atol=1e-09)

def test_qsc_noobs_r2_from_matrix_roundtrip_s2_9():
    rng = np.random.default_rng(31)
    for _ in range(8):
        x = float(rng.uniform(-2.0, 2.0))
        z = float(rng.uniform(-2.0, 2.0))
        a = float(rng.uniform(-2.0, 2.0))
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        u = cirq.unitary(g)
        g2 = cirq.PhasedXZGate.from_matrix(u)
        u2 = cirq.unitary(g2)
        overlap = abs(np.trace(u.conj().T @ u2)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_from_matrix_identity_and_paulis_s2_10():
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    for mat in (I, X, Y, Z):
        g = cirq.PhasedXZGate.from_matrix(mat)
        u = cirq.unitary(g)
        overlap = abs(np.trace(mat.conj().T @ u)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_from_zyz_exponents_parameter_mapping_s2_11():
    g = cirq.PhasedXZGate.from_zyz_exponents(z0=0.25, y=0.5, z1=0.75)
    np.testing.assert_allclose(g.axis_phase_exponent, -0.25 + 0.5, atol=1e-09)
    np.testing.assert_allclose(g.x_exponent, 0.5, atol=1e-09)
    np.testing.assert_allclose(g.z_exponent, 0.25 + 0.75, atol=1e-09)

def test_qsc_noobs_r2_pow_identity_and_inverse_s2_12():
    rng = np.random.default_rng(53)
    for _ in range(6):
        x = float(rng.uniform(-2.0, 2.0))
        z = float(rng.uniform(-2.0, 2.0))
        a = float(rng.uniform(-2.0, 2.0))
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert g ** 1 is g
        g_inv = g ** (-1)
        u = cirq.unitary(g)
        u_inv = cirq.unitary(g_inv)
        np.testing.assert_allclose(u @ u_inv, np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pow_other_exponent_notimplemented_s2_13():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    assert g.__pow__(2) is NotImplemented
    assert g.__pow__(0.5) is NotImplemented

def test_qsc_noobs_r2_phase_by_shifts_axis_phase_s2_14():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    for turns in (0.0, 0.25, -0.5, 1.0):
        gp = g._phase_by_(turns, 0)
        np.testing.assert_allclose(gp.x_exponent, g.x_exponent, atol=1e-09)
        np.testing.assert_allclose(gp.z_exponent, g.z_exponent, atol=1e-09)
        np.testing.assert_allclose(gp.axis_phase_exponent, g.axis_phase_exponent + turns * 2, atol=1e-09)

def test_qsc_noobs_r2_phase_by_bad_qubit_index_raises_s2_15():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    with pytest.raises(AssertionError):
        g._phase_by_(0.25, 1)

def test_qsc_noobs_r2_resolve_complex_exponent_raises_s2_16():
    x = sympy.Symbol('x')
    g = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.25)
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(cirq.ParamResolver({'x': 1 + 2j}), recursive=False)
    g2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=x, axis_phase_exponent=0.25)
    with pytest.raises(ValueError, match='Complex exponent'):
        g2._resolve_parameters_(cirq.ParamResolver({'x': 1 + 2j}), recursive=False)
    g3 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=x)
    with pytest.raises(ValueError, match='Complex exponent'):
        g3._resolve_parameters_(cirq.ParamResolver({'x': 1 + 2j}), recursive=False)

def test_qsc_noobs_r2_resolve_integer_exponent_converts_to_float_s2_17():
    x = sympy.Symbol('x')
    g = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.25)
    resolved = g._resolve_parameters_(cirq.ParamResolver({'x': 1}), recursive=False)
    assert isinstance(resolved.x_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 1.0, atol=1e-09)

def test_qsc_noobs_r2_stabilizer_effect_clifford_table_s2_18():
    for x, z, a in pxz._clifford_as_phasedzx_params():
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert g._has_stabilizer_effect_() is True, (x, z, a)
        cg = g.canonical_clifford()
        assert cg is not None
        u1 = cirq.unitary(g)
        u2 = cirq.unitary(cg)
        overlap = abs(np.trace(u1.conj().T @ u2)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_stabilizer_effect_non_clifford_s2_19():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert g._has_stabilizer_effect_() is False
    assert g.canonical_clifford() is None

def test_qsc_noobs_r2_stabilizer_effect_parameterized_false_s2_20():
    g = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert g._has_stabilizer_effect_() is False
    assert g.canonical_clifford() is None

def test_qsc_noobs_r2_canonical_clifford_returns_self_when_already_canonical_s2_21():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.5)
    cg = g.canonical_clifford()
    assert cg is g

def test_qsc_noobs_r2_canonical_clifford_rounds_near_clifford_s2_22():
    g = cirq.PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.5)
    assert g._has_stabilizer_effect_() is True
    cg = g.canonical_clifford()
    assert cg is not None
    np.testing.assert_allclose(cg.x_exponent, 0.5, atol=1e-09)
    np.testing.assert_allclose(cg.axis_phase_exponent, 0.5, atol=1e-09)

def test_qsc_noobs_r2_canonical_xza_mod_2_branches_s2_23():
    x, z, a = pxz._canonical_xza_mod_2(-0.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5, atol=1e-09)
    np.testing.assert_allclose(a, 1.0, atol=1e-09)
    x, z, a = pxz._canonical_xza_mod_2(0.0, 0.5, 0.73)
    assert x == 0.0
    assert a == 0.0
    np.testing.assert_allclose(z, 0.5, atol=1e-09)
    x, z, a = pxz._canonical_xza_mod_2(1.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5, atol=1e-09)
    np.testing.assert_allclose(a, 1.0, atol=1e-09)
    x, z, a = pxz._canonical_xza_mod_2(1.0, 0.5, 0.25)
    assert x == 1.0
    assert z == 0.0
    np.testing.assert_allclose(a, 0.5, atol=1e-09)

def test_qsc_noobs_r2_diagram_str_repr_json_s2_24():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    s = str(g)
    assert s.startswith('PhXZ(')
    assert 'a=' in s and 'x=' in s and ('z=' in s)
    r = repr(g)
    assert r.startswith('cirq.PhasedXZGate(')
    g2 = eval(r, {'cirq': cirq})
    assert g2 == g
    d = g._json_dict_()
    assert set(d.keys()) == {'axis_phase_exponent', 'x_exponent', 'z_exponent'}
    g3 = cirq.PhasedXZGate(**d)
    assert g3 == g

def test_qsc_noobs_r2_diagram_info_formatting_s2_25():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols[0].startswith('PhXZ(')
    assert 'a=0.19' in info.wire_symbols[0]
    assert 'x=0.37' in info.wire_symbols[0]
    assert 'z=0.73' in info.wire_symbols[0]

def test_qsc_noobs_r2_value_equality_parameterized_s2_26():
    a = sympy.Symbol('a')
    g1 = cirq.PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.25)
    g2 = cirq.PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.25)
    g3 = cirq.PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.26)
    assert g1 == g2
    assert g1 != g3

def test_qsc_noobs_r2_gate_protocols_s2_27():
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert g._num_qubits_() == 1
    assert g._qid_shape_() == (2,)
    assert g._has_unitary_() is True
    assert cirq.num_qubits(g) == 1
    assert cirq.qid_shape(g) == (2,)
    assert cirq.has_unitary(g) is True

def test_qsc_noobs_r2_two_qubit_circuit_asymmetry_s2_28():
    q0, q1 = cirq.LineQubit.range(2)
    g0 = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g1 = cirq.PhasedXZGate(x_exponent=0.11, z_exponent=0.29, axis_phase_exponent=0.53)
    c = cirq.Circuit([g0(q0), g1(q1), cirq.CNOT(q0, q1)])
    u = cirq.unitary(c)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    u_swapped = swap @ u @ swap
    assert not np.allclose(u, u_swapped, atol=1e-06)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_canonical_half_integer_x_with_z_s2_29():
    for x in (0.5, 1.5):
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.37, axis_phase_exponent=0.19)
        c = g._canonical()
        u1 = cirq.unitary(g)
        u2 = cirq.unitary(c)
        overlap = abs(np.trace(u1.conj().T @ u2)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_canonical_z_boundaries_s2_30():
    for z in (0.0, 1.0, -1.0, 2.0, -2.0):
        g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=z, axis_phase_exponent=0.19)
        c = g._canonical()
        u1 = cirq.unitary(g)
        u2 = cirq.unitary(c)
        overlap = abs(np.trace(u1.conj().T @ u2)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
        assert -1.0 - 1e-09 <= c.z_exponent <= 1.0 + 1e-09

def test_qsc_noobs_r2_canonical_axis_phase_boundary_s2_31():
    for a in (1.0, -1.0, 2.0, -2.0):
        g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=a)
        c = g._canonical()
        u1 = cirq.unitary(g)
        u2 = cirq.unitary(c)
        overlap = abs(np.trace(u1.conj().T @ u2)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
        assert -1.0 - 1e-09 <= c.axis_phase_exponent <= 1.0 + 1e-09

def test_qsc_noobs_r2_pauli_expansion_reconstructs_unitary_s2_32():
    rng = np.random.default_rng(67)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    for _ in range(6):
        x = float(rng.uniform(-2.0, 2.0))
        z = float(rng.uniform(-2.0, 2.0))
        a = float(rng.uniform(-2.0, 2.0))
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        pe = g._pauli_expansion_()
        u_recon = pe['I'] * I + pe['X'] * X + pe['Y'] * Y + pe['Z'] * Z
        u = cirq.unitary(g)
        np.testing.assert_allclose(u_recon, u, rtol=1e-06, atol=1e-07)
