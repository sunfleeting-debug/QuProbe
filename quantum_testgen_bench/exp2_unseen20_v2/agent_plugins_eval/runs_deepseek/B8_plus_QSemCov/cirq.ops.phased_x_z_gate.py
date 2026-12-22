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
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz

def _pauli_matrices():
    return {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _reference_pauli_expansion(gate: cirq.PhasedXZGate):
    """First-principles reference for the Pauli expansion of a PhasedXZGate.

    The gate is defined as Z^{-a} X^x Z^{a} Z^z (time order), i.e. the unitary
    is  U = Z^{z+a} X^x Z^{-a}  (up to the convention used by cirq).
    We compute the expansion coefficients directly from the unitary matrix
    using the Pauli trace formula:  c_P = Tr(P U) / 2.
    """
    U = cirq.unitary(gate)
    P = _pauli_matrices()
    return {k: np.trace(P[k] @ U) / 2.0 for k in ('I', 'X', 'Y', 'Z')}

def test_qsc_r1_pauli_expansion_all_keys_nonzero_imaginary_s1_1():
    """Exercise every key I/X/Y/Z of _pauli_expansion_ with fractional
    parameters so that the imaginary parts of Y and Z coefficients are
    strictly nonzero, and verify quantitatively against the unitary."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    expansion = gate._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'missing key {key}'
        val = expansion[key]
        assert isinstance(val, complex)
    assert abs(np.imag(expansion['Y'])) > 0.001
    assert abs(np.imag(expansion['Z'])) > 0.001
    ref = _reference_pauli_expansion(gate)
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(expansion[key], ref[key], rtol=1e-06, atol=1e-07, err_msg=f'Pauli expansion mismatch for {key}')
    x_angle = np.pi * gate.x_exponent / 2
    z_angle = np.pi * gate.z_exponent / 2
    axis_angle = np.pi * gate.axis_phase_exponent
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    np.testing.assert_allclose(expansion['I'], phase * cx * np.cos(z_angle), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(expansion['X'], -1j * phase * sx * np.cos(z_angle + axis_angle), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(expansion['Y'], -1j * phase * sx * np.sin(z_angle + axis_angle), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(expansion['Z'], -1j * phase * cx * np.sin(z_angle), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_expansion_reconstructs_unitary_s1_2():
    """The Pauli expansion must reconstruct the exact unitary matrix."""
    P = _pauli_matrices()
    for x, z, a in [(0.37, 0.73, 0.19), (0.5, 0.25, 0.125), (1.0, 0.0, 0.25)]:
        gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        expansion = gate._pauli_expansion_()
        reconstructed = sum((expansion[k] * P[k] for k in ('I', 'X', 'Y', 'Z')))
        np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_expansion_parameterized_returns_notimplemented_s1_3():
    """Parameterized gates must return NotImplemented from _pauli_expansion_."""
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r1_unitary_matches_decomposition_s1_4():
    """The unitary must match the Z^{-a} X^x Z^{a+z} decomposition."""
    q = cirq.LineQubit(0)
    for x, z, a in [(0.37, 0.73, 0.19), (0.5, 0.0, 0.0), (1.0, 0.5, 0.25)]:
        gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        circuit = cirq.Circuit(gate._decompose_([q]))
        np.testing.assert_allclose(cirq.unitary(circuit), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_by_s1_5():
    """_phase_by_ must shift the axis phase exponent by 2*phase_turns."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    phased = gate._phase_by_(0.125, 0)
    assert phased.axis_phase_exponent == pytest.approx(0.19 + 0.25)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent

def test_qsc_r1_parameter_resolution_and_complex_rejection_s1_6():
    """Resolve parameters and reject complex exponents."""
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    assert gate._is_parameterized_()
    assert gate._parameter_names_() == {'x', 'z', 'a'}
    resolved = cirq.resolve_parameters(gate, {'x': 0.37, 'z': 0.73, 'a': 0.19})
    assert not resolved._is_parameterized_()
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'x': 0.5 + 0.5j, 'z': 0.5, 'a': 0.5})

def test_qsc_r1_stabilizer_and_clifford_s1_7():
    """Clifford gates must be detected and canonicalized."""
    cliff = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cliff._has_stabilizer_effect_()
    assert cliff.canonical_clifford() is not None
    non_cliff = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not non_cliff._has_stabilizer_effect_()
    assert non_cliff.canonical_clifford() is None

def test_qsc_r1_repr_str_json_s1_8():
    """repr/str/json round-trip must preserve the gate."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert eval(repr(gate)) == gate
    assert 'PhXZ' in str(gate)
    d = gate._json_dict_()
    assert d['x_exponent'] == 0.37
    assert d['z_exponent'] == 0.73
    assert d['axis_phase_exponent'] == 0.19

def test_qsc_r1_with_z_exponent_s1_9():
    """with_z_exponent must only change z_exponent."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    new = gate.with_z_exponent(0.25)
    assert new.z_exponent == 0.25
    assert new.x_exponent == gate.x_exponent
    assert new.axis_phase_exponent == gate.axis_phase_exponent

# === Segment 2 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz

def _pauli_matrices_s2():
    return {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _reference_pauli_expansion_s2(gate: cirq.PhasedXZGate):
    """First-principles reference for the Pauli expansion of a PhasedXZGate.

    Coefficients are computed directly from the unitary matrix using the
    Pauli trace formula:  c_P = Tr(P U) / 2.
    """
    U = cirq.unitary(gate)
    P = _pauli_matrices_s2()
    return {k: np.trace(P[k] @ U) / 2.0 for k in ('I', 'X', 'Y', 'Z')}

def test_qsc_r1_from_matrix_roundtrip_s2_1():
    """from_matrix must recover a gate whose unitary matches the input up to phase."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = cirq.PhasedXZGate.from_matrix(U)
    U_gate = cirq.unitary(gate)
    overlap = abs(np.trace(U.conj().T @ U_gate)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_gate @ U_gate.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_from_zyz_angles_and_exponents_s2_2():
    """from_zyz_angles / from_zyz_exponents must produce consistent gates."""
    z0, y, z1 = (0.37, 0.73, 0.19)
    g_angles = cirq.PhasedXZGate.from_zyz_angles(z0, y, z1)
    g_exps = cirq.PhasedXZGate.from_zyz_exponents(z0 / np.pi, y / np.pi, z1 / np.pi)
    U_angles = cirq.unitary(g_angles)
    U_exps = cirq.unitary(g_exps)
    overlap = abs(np.trace(U_angles.conj().T @ U_exps)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    rz0 = cirq.unitary(cirq.rz(z0))
    ry = cirq.unitary(cirq.ry(y))
    rz1 = cirq.unitary(cirq.rz(z1))
    U_ref = rz1 @ ry @ rz0
    overlap_ref = abs(np.trace(U_ref.conj().T @ U_angles)) / 2.0
    np.testing.assert_allclose(overlap_ref, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pow_inverse_s2_3():
    """gate ** -1 must be the inverse unitary."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    inv = gate ** (-1)
    np.testing.assert_allclose(cirq.unitary(inv), cirq.unitary(gate).conj().T, rtol=1e-06, atol=1e-07)
    assert gate ** 1 is gate
    with pytest.raises(TypeError):
        _ = gate ** 2

def test_qsc_r1_canonical_and_value_equality_s2_4():
    """Canonicalization and value equality must be consistent."""
    g1 = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g2 = cirq.PhasedXZGate(x_exponent=0.37 + 2, z_exponent=0.73, axis_phase_exponent=0.19)
    overlap = abs(np.trace(cirq.unitary(g1).conj().T @ cirq.unitary(g2))) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    assert g1 != g2
    c = g1._canonical()
    np.testing.assert_allclose(cirq.unitary(c), cirq.unitary(g1), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_expansion_all_keys_s2_5():
    """Exercise every key ('I','X','Y','Z') of _pauli_expansion_ with exact values."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    expansion = gate._pauli_expansion_()
    ref = _reference_pauli_expansion_s2(gate)
    P = _pauli_matrices_s2()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'missing Pauli key {key}'
        val = expansion[key]
        np.testing.assert_allclose(val, ref[key], rtol=1e-06, atol=1e-07)
    U_recon = sum((expansion[k] * P[k] for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(U_recon, cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    assert abs(expansion['X']) + abs(expansion['Y']) + abs(expansion['Z']) > 0.001

# === Segment 3 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz

def _pauli_matrices_s3():
    return {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _reference_pxz_unitary(x, z, a):
    """Independent first-principles reference: Z^{-a} X^x Z^{a} Z^z (time order)."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        return np.cos(np.pi * t / 2) * np.eye(2) - 1j * np.sin(np.pi * t / 2) * X
    return zpow(a + z) @ xpow(x) @ zpow(-a)

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s3_1():
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r2_pauli_expansion_half_turn_and_zero_cases_s3_2():
    """Boundary cases: x=0 (pure Z rotation) and x=1 (X rotation) exercise
    the sin/cos branches of the Pauli expansion."""
    g0 = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    e0 = g0._pauli_expansion_()
    np.testing.assert_allclose(e0['X'], 0.0, atol=1e-12)
    np.testing.assert_allclose(e0['Y'], 0.0, atol=1e-12)
    np.testing.assert_allclose(e0['I'], np.exp(1j * np.pi * 0.25) * np.cos(np.pi * 0.25), atol=1e-12)
    np.testing.assert_allclose(e0['Z'], -1j * np.exp(1j * np.pi * 0.25) * np.sin(np.pi * 0.25), atol=1e-12)
    g1 = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    e1 = g1._pauli_expansion_()
    np.testing.assert_allclose(e1['I'], 0.0, atol=1e-12)
    np.testing.assert_allclose(e1['Z'], 0.0, atol=1e-12)
    np.testing.assert_allclose(e1['X'], -1j * np.exp(1j * np.pi / 2), atol=1e-12)
    np.testing.assert_allclose(e1['Y'], 0.0, atol=1e-12)

def test_qsc_r2_resolve_parameters_complex_raises_s3_3():
    """Complex (non-real) exponents must raise ValueError for each parameter."""
    for sym_name in ('x', 'z', 'a'):
        params = {'x': 0.5, 'z': 0.5, 'a': 0.5}
        params[sym_name] = 0.5 + 0.25j
        gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
        with pytest.raises(ValueError, match='Complex exponent'):
            cirq.resolve_parameters(gate, cirq.ParamResolver(params))

def test_qsc_r2_resolve_parameters_recursive_and_numeric_equivalence_s3_4():
    """Resolved gate must be value-equal to the directly constructed gate."""
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    resolved = cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 0.37, 'z': 0.73, 'a': 0.19}))
    direct = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert resolved == direct
    np.testing.assert_allclose(resolved._unitary_(), direct._unitary_(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_from_matrix_roundtrip_s3_5():
    """from_matrix(gate._unitary_()) must reproduce the same unitary."""
    x, z, a = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = gate._unitary_()
    recovered = cirq.PhasedXZGate.from_matrix(u)
    np.testing.assert_allclose(recovered._unitary_(), u, rtol=1e-08, atol=1e-08)

def test_qsc_r2_canonical_idempotent_and_unitary_preserving_s3_6():
    """_canonical() must be idempotent and preserve the unitary up to global phase."""
    for x, z, a in [(0.37, 0.73, 0.19), (-0.4, 1.3, 2.7), (1.5, 0.2, 0.9), (0.0, 0.5, 0.3)]:
        gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = gate._canonical()
        c2 = c._canonical()
        assert c == c2
        u = gate._unitary_()
        uc = c._unitary_()
        overlap = abs(np.trace(u.conj().T @ uc)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r2_parameter_names_and_is_parameterized_s3_7():
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert gate._unitary_() is None
    assert not gate._has_unitary_()
    concrete = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not cirq.is_parameterized(concrete)
    assert cirq.parameter_names(concrete) == set()
    assert concrete._has_unitary_()

def test_qsc_r2_stabilizer_effect_and_canonical_clifford_s3_8():
    """Clifford gates must be detected; non-Clifford gates must not."""
    clifford = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert clifford._has_stabilizer_effect_()
    assert clifford.canonical_clifford() is not None
    non_clifford = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not non_clifford._has_stabilizer_effect_()
    assert non_clifford.canonical_clifford() is None
    param = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not param._has_stabilizer_effect_()

def test_qsc_r2_canonical_clifford_rounds_near_clifford_s3_9():
    """A gate within tolerance of a Clifford must return the exact Clifford."""
    near = cirq.PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    assert near._has_stabilizer_effect_()
    canon = near.canonical_clifford()
    assert canon is not None
    assert canon.x_exponent == 0.5
    assert canon.z_exponent == 0.0
    assert canon.axis_phase_exponent == 0.0

def test_qsc_r2_circuit_diagram_and_repr_s3_10():
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    info = cirq.circuit_diagram_info(gate)
    assert info.wire_symbols[0].startswith('PhXZ(')
    assert 'a=' in info.wire_symbols[0]
    assert 'x=' in info.wire_symbols[0]
    assert 'z=' in info.wire_symbols[0]
    assert str(gate) == info.wire_symbols[0]
    r = repr(gate)
    assert 'cirq.PhasedXZGate(' in r
    assert 'axis_phase_exponent=' in r
    assert 'x_exponent=' in r
    assert 'z_exponent=' in r

def test_qsc_r2_json_roundtrip_s3_11():
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    d = gate._json_dict_()
    assert d['x_exponent'] == 0.37
    assert d['z_exponent'] == 0.73
    assert d['axis_phase_exponent'] == 0.19
    restored = cirq.PhasedXZGate(**d)
    assert restored == gate
    np.testing.assert_allclose(restored._unitary_(), gate._unitary_(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_canonical_xza_mod_2_helper_s3_12():
    """Directly exercise the module-level _canonical_xza_mod_2 helper."""
    x, z, a = pxz._canonical_xza_mod_2(0.37, 0.73, 0.19)
    assert 0.0 <= x <= 1.0
    assert 0.0 <= z < 2.0
    assert 0.0 <= a < 2.0
    x0, z0, a0 = pxz._canonical_xza_mod_2(0.0, 0.5, 0.3)
    assert x0 == 0.0
    assert a0 == 0.0
    x1, z1, a1 = pxz._canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x1 == 1.0
    assert z1 == 0.0
    assert a1 == pytest.approx(0.25)

def test_qsc_r2_clifford_params_cache_s3_13():
    """_clifford_as_phasedzx_params must be a non-empty frozenset of triples."""
    params = pxz._clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) > 0
    for triple in params:
        assert len(triple) == 3
        assert all((isinstance(v, float) for v in triple))
    assert pxz._clifford_as_phasedzx_params() is params

# === Segment 4 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz

def _pauli_matrices_s4():
    return {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _reference_pxz_unitary_s4(x, z, a):
    """Independent first-principles reference: Z^{-a} X^x Z^{a} Z^z (time order)."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        return np.cos(np.pi * t / 2) * np.eye(2) - 1j * np.sin(np.pi * t / 2) * X
    return zpow(a + z) @ xpow(x) @ zpow(-a)

def test_qsc_r2_inverse_roundtrip_s4_1():
    """gate ** -1 must be the exact inverse of gate."""
    x, z, a = (0.37, 0.73, 0.19)
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    inv = gate ** (-1)
    u = gate._unitary_()
    u_inv = inv._unitary_()
    np.testing.assert_allclose(u_inv @ u, np.eye(2), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(u @ u_inv, np.eye(2), rtol=1e-10, atol=1e-10)
    assert gate ** 1 is gate
    with pytest.raises(TypeError):
        _ = gate ** 0.5
