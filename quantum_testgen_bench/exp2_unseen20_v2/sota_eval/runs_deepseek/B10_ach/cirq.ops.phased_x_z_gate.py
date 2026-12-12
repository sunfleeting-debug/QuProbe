# === Segment 0 ===
import math
import numpy as np
import pytest
import sympy
import cirq

def test_init_and_properties_s0_1_s0_1():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert gate.x_exponent == 0.1
    assert gate.z_exponent == 0.2
    assert gate.axis_phase_exponent == 0.3

def test_num_qubits_s0_2_s0_2():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert cirq.num_qubits(gate) == 1

def test_from_zyz_angles_s0_3_s0_3():
    gate = cirq.PhasedXZGate.from_zyz_angles(0.1, 0.2, 0.3)
    assert isinstance(gate, cirq.PhasedXZGate)
    assert gate.x_exponent == pytest.approx(0.2 / np.pi)
    assert gate.z_exponent == pytest.approx((0.1 + 0.3) / np.pi)
    assert gate.axis_phase_exponent == pytest.approx(-0.1 / np.pi + 0.5)

def test_from_zyz_exponents_s0_4_s0_4():
    gate = cirq.PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.2, z1=0.3)
    assert gate.x_exponent == 0.2
    assert gate.z_exponent == pytest.approx(0.4)
    assert gate.axis_phase_exponent == pytest.approx(0.4)

def test_from_matrix_roundtrip_s0_5_s0_5():
    gate = cirq.PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    mat = cirq.unitary(gate)
    recovered = cirq.PhasedXZGate.from_matrix(mat)
    np.testing.assert_allclose(cirq.unitary(recovered), mat, atol=1e-08)

def test_with_z_exponent_s0_6_s0_6():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    new_gate = gate.with_z_exponent(0.7)
    assert new_gate.z_exponent == 0.7
    assert new_gate.x_exponent == 0.1
    assert new_gate.axis_phase_exponent == 0.3

def test_has_unitary_s0_7_s0_7():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert cirq.has_unitary(gate)

def test_unitary_is_unitary_s0_8_s0_8():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    mat = cirq.unitary(gate)
    assert mat.shape == (2, 2)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-08)

def test_unitary_matches_decomposition_s0_9_s0_9():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate._decompose_([q]))
    np.testing.assert_allclose(cirq.unitary(circuit), cirq.unitary(gate), atol=1e-08)

def test_unitary_half_x_exponent_s0_10_s0_10():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    mat = cirq.unitary(gate)
    np.testing.assert_allclose(mat, cirq.unitary(cirq.X ** 0.5), atol=1e-08)

def test_decompose_s0_11_s0_11():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    q = cirq.LineQubit(0)
    ops = list(gate._decompose_([q]))
    assert len(ops) == 3

def test_pow_identity_s0_12_s0_12():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert gate ** 1 is gate

def test_pow_inverse_s0_13_s0_13():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    inv = gate ** (-1)
    assert isinstance(inv, cirq.PhasedXZGate)
    np.testing.assert_allclose(cirq.unitary(gate) @ cirq.unitary(inv), np.eye(2), atol=1e-08)

def test_pow_other_returns_notimplemented_s0_14_s0_14():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert gate.__pow__(2) is NotImplemented

def test_is_parameterized_false_s0_15_s0_15():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert not cirq.is_parameterized(gate)

def test_is_parameterized_true_s0_16_s0_16():
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.3)
    assert cirq.is_parameterized(gate)

def test_parameter_names_s0_17_s0_17():
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}

def test_resolve_parameters_s0_18_s0_18():
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    resolved = cirq.resolve_parameters(gate, {'x': 0.1, 'z': 0.2, 'a': 0.3})
    assert resolved.x_exponent == 0.1
    assert resolved.z_exponent == 0.2
    assert resolved.axis_phase_exponent == 0.3

def test_resolve_parameters_complex_raises_s0_19_s0_19():
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.3)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'x': 1 + 2j})

def test_phase_by_s0_20_s0_20():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    phased = gate._phase_by_(0.25, 0)
    assert phased.axis_phase_exponent == pytest.approx(0.3 + 0.5)
    assert phased.x_exponent == 0.1
    assert phased.z_exponent == 0.2

def test_pauli_expansion_s0_21_s0_21():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}

def test_pauli_expansion_parameterized_raises_s0_22_s0_22():
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.3)
    with pytest.raises(TypeError):
        cirq.pauli_expansion(gate)

def test_circuit_diagram_info_s0_23_s0_23():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    info = cirq.circuit_diagram_info(gate)
    assert info.wire_symbols[0].startswith('PhXZ(')

def test_str_s0_24_s0_24():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert str(gate).startswith('PhXZ(')

def test_repr_s0_25_s0_25():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    r = repr(gate)
    assert r.startswith('cirq.PhasedXZGate(')
    assert 'x_exponent=0.1' in r
    assert 'z_exponent=0.2' in r
    assert 'axis_phase_exponent=0.3' in r

def test_repr_eval_roundtrip_s0_26_s0_26():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert eval(repr(gate), {'cirq': cirq}) == gate

def test_json_dict_s0_27_s0_27():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    d = gate._json_dict_()
    assert d['x_exponent'] == 0.1
    assert d['z_exponent'] == 0.2
    assert d['axis_phase_exponent'] == 0.3

def test_value_equality_s0_28_s0_28():
    g1 = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    g2 = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    g3 = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.4)
    assert g1 == g2
    assert g1 != g3
    assert hash(g1) == hash(g2)

def test_canonical_s0_29_s0_29():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=2.5, axis_phase_exponent=3.0)
    c = gate._canonical()
    assert 0 <= c.x_exponent <= 1
    assert -1 <= c.z_exponent <= 1
    assert -1 <= c.axis_phase_exponent <= 1

def test_canonical_xza_mod_2_s0_30_s0_30():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(0.5, 0.5, 0.5)
    assert 0 <= x <= 1
    assert 0 <= z < 2
    assert 0 <= a < 2

def test_has_stabilizer_effect_true_s0_31_s0_31():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.has_stabilizer_effect(gate)

def test_has_stabilizer_effect_false_s0_32_s0_32():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert not cirq.has_stabilizer_effect(gate)

def test_has_stabilizer_effect_parameterized_s0_33_s0_33():
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.3)
    assert not cirq.has_stabilizer_effect(gate)

def test_canonical_clifford_returns_gate_s0_34_s0_34():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = gate.canonical_clifford()
    assert c is not None
    assert isinstance(c, cirq.PhasedXZGate)

def test_canonical_clifford_returns_none_s0_35_s0_35():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert gate.canonical_clifford() is None

def test_qasm_s0_36_s0_36():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(cirq.Circuit(gate(q)))
    assert 'u' in qasm.lower() or 'U' in qasm

def test_unitary_parameterized_returns_none_s0_37_s0_37():
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.3)
    assert gate._unitary_() is None
    assert not cirq.has_unitary(gate)
import math
import numpy as np
import pytest
import sympy
import cirq

def test_from_zyz_angles_matches_exponents_s1_1_s0_38():
    g = cirq.PhasedXZGate.from_zyz_angles(0.3, 0.7, 1.1)
    expected = cirq.PhasedXZGate.from_zyz_exponents(0.3 / np.pi, 0.7 / np.pi, 1.1 / np.pi)
    assert g == expected

def test_from_zyz_exponents_identity_s1_2_s0_39():
    g = cirq.PhasedXZGate.from_zyz_exponents(0.0, 0.0, 0.0)
    assert cirq.unitary(g) == pytest.approx(np.eye(2))

def test_with_z_exponent_preserves_other_fields_s1_3_s0_40():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    g2 = g.with_z_exponent(0.9)
    assert g2.x_exponent == 0.3
    assert g2.axis_phase_exponent == 0.5
    assert g2.z_exponent == 0.9

def test_with_z_exponent_accepts_symbolic_s1_4_s0_41():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    s = sympy.Symbol('s')
    g2 = g.with_z_exponent(s)
    assert g2.z_exponent is s
    assert cirq.is_parameterized(g2)

def test_pow_one_returns_self_s1_5_s0_42():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g ** 1 is g

def test_pow_negative_one_is_inverse_s1_6_s0_43():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    inv = g ** (-1)
    assert cirq.unitary(g) @ cirq.unitary(inv) == pytest.approx(np.eye(2))

def test_pow_other_exponent_returns_notimplemented_s1_7_s0_44():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g.__pow__(0.5) is NotImplemented

def test_parameterized_gate_has_no_unitary_s1_8_s0_45():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.is_parameterized(g)
    assert not cirq.has_unitary(g)
    assert cirq.unitary(g, default=None) is None

def test_parameter_names_union_s1_9_s0_46():
    a, b, c = sympy.symbols('a b c')
    g = cirq.PhasedXZGate(x_exponent=a, z_exponent=b, axis_phase_exponent=c)
    assert cirq.parameter_names(g) == {'a', 'b', 'c'}

def test_resolve_parameters_basic_s1_10_s0_47():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    resolved = cirq.resolve_parameters(g, {'s': 0.5})
    assert resolved.x_exponent == 0.5
    assert not cirq.is_parameterized(resolved)

def test_resolve_parameters_complex_raises_s1_11_s0_48():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'s': 1 + 2j})

def test_resolve_parameters_complex_z_raises_s1_12_s0_49():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=s, axis_phase_exponent=0.0)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'s': 1j})

def test_resolve_parameters_complex_axis_raises_s1_13_s0_50():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=s)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'s': 1j})

def test_resolve_parameters_real_int_becomes_float_s1_14_s0_51():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    resolved = cirq.resolve_parameters(g, {'s': 1})
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 1.0

def test_phase_by_shifts_axis_phase_s1_15_s0_52():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    phased = cirq.phase_by(g, 0.25, 0)
    assert phased.axis_phase_exponent == pytest.approx(0.5 + 0.5)
    assert phased.x_exponent == 0.3
    assert phased.z_exponent == 0.4

def test_phase_by_bad_qubit_index_raises_s1_16_s0_53():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    with pytest.raises(AssertionError):
        cirq.phase_by(g, 0.25, 1)

def test_pauli_expansion_parameterized_returns_notimplemented_s1_17_s0_54():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._pauli_expansion_() is NotImplemented

def test_pauli_expansion_identity_s1_18_s0_55():
    g = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    expansion = g._pauli_expansion_()
    assert expansion['I'] == pytest.approx(1.0)
    assert expansion['X'] == pytest.approx(0.0)
    assert expansion['Y'] == pytest.approx(0.0)
    assert expansion['Z'] == pytest.approx(0.0)

def test_pauli_expansion_matches_unitary_s1_19_s0_56():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    expansion = g._pauli_expansion_()
    pauli_map = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.array([[1, 0], [0, -1]])}
    reconstructed = sum((coef * pauli_map[name] for name, coef in expansion.items()))
    assert reconstructed == pytest.approx(cirq.unitary(g))

def test_circuit_diagram_info_format_s1_20_s0_57():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols[0].startswith('PhXZ(')
    assert 'a=' in info.wire_symbols[0]
    assert 'x=' in info.wire_symbols[0]
    assert 'z=' in info.wire_symbols[0]

def test_str_matches_diagram_symbol_s1_21_s0_58():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert str(g) == cirq.circuit_diagram_info(g).wire_symbols[0]

def test_repr_roundtrip_s1_22_s0_59():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert eval(repr(g), {'cirq': cirq}) == g

def test_repr_symbolic_roundtrip_s1_23_s0_60():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    assert eval(repr(g), {'cirq': cirq, 'sympy': sympy}) == g

def test_json_dict_keys_s1_24_s0_61():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    d = g._json_dict_()
    assert set(d.keys()) == {'axis_phase_exponent', 'x_exponent', 'z_exponent'}

def test_has_stabilizer_effect_parameterized_false_s1_25_s0_62():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not cirq.has_stabilizer_effect(g)

def test_has_stabilizer_effect_clifford_true_s1_26_s0_63():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.has_stabilizer_effect(g)

def test_has_stabilizer_effect_non_clifford_false_s1_27_s0_64():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert not cirq.has_stabilizer_effect(g)

def test_canonical_clifford_returns_none_for_non_clifford_s1_28_s0_65():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g.canonical_clifford() is None

def test_canonical_clifford_returns_self_when_already_canonical_s1_29_s0_66():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is g

def test_canonical_clifford_returns_canonicalized_s1_30_s0_67():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=2.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_xza_mod_2_negative_x_s1_31_s0_68():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_zero_x_resets_axis_s1_32_s0_69():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(0.0, 0.0, 0.7)
    assert x == 0.0
    assert a == 0.0

def test_canonical_xza_mod_2_x_greater_than_one_s1_33_s0_70():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_one_z_nonzero_s1_34_s0_71():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.25)

def test_canonical_xza_mod_2_modulo_two_s1_35_s0_72():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(0.5, 2.5, 3.5)
    assert z == pytest.approx(0.5)
    assert a == pytest.approx(1.5)

def test_clifford_as_phasedzx_params_is_frozenset_s1_36_s0_73():
    params = cirq.ops.phased_x_z_gate._clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.25) in params

def test_canonical_identity_s1_37_s0_74():
    g = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.7)
    c = g._canonical()
    assert c.x_exponent == 0.0
    assert c.axis_phase_exponent == 0.0

def test_canonical_negative_x_s1_38_s0_75():
    g = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(1.0)

def test_canonical_x_greater_than_one_s1_39_s0_76():
    g = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(1.0)

def test_canonical_x_one_z_nonzero_s1_40_s0_77():
    g = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == 1.0
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == pytest.approx(0.25)

def test_canonical_symbolic_unchanged_s1_41_s0_78():
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent is s

def test_value_equality_periodic_s1_42_s0_79():
    g1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=2.0, axis_phase_exponent=0.0)
    assert g1 == g2

def test_value_equality_parameterized_uses_raw_values_s1_43_s0_80():
    s = sympy.Symbol('s')
    g1 = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    g3 = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.5)
    assert g1 == g2
    assert g1 != g3

def test_from_matrix_roundtrip_s1_44_s0_81():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    u = cirq.unitary(g)
    g2 = cirq.PhasedXZGate.from_matrix(u)
    assert cirq.unitary(g2) == pytest.approx(u)

def test_from_matrix_identity_s1_45_s0_82():
    g = cirq.PhasedXZGate.from_matrix(np.eye(2))
    assert cirq.unitary(g) == pytest.approx(np.eye(2))

def test_decompose_yields_three_ops_s1_46_s0_83():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    q = cirq.LineQubit(0)
    ops = list(cirq.decompose_once(g(q)))
    assert len(ops) == 3

def test_decompose_matches_unitary_s1_47_s0_84():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.decompose_once(g(q)))
    assert cirq.unitary(circuit) == pytest.approx(cirq.unitary(g))

def test_num_qubits_s1_48_s0_85():
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert cirq.num_qubits(g) == 1

def test_unitary_half_x_exponent_is_unitary_s1_49_s0_86():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    assert u.shape == (2, 2)
    assert u @ u.conj().T == pytest.approx(np.eye(2))

def test_unitary_half_x_exponent_matches_decomposition_s1_50_s0_87():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.decompose_once(g(q)))
    assert cirq.unitary(g) == pytest.approx(cirq.unitary(circuit))

def test_unitary_quarter_x_exponent_s1_51_s0_88():
    g = cirq.PhasedXZGate(x_exponent=0.25, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    assert u.shape == (2, 2)
    assert u @ u.conj().T == pytest.approx(np.eye(2))

# === Segment 1 ===
import cirq
import numpy as np
import pytest

def test_canonical_clifford_swapped_args_s1_52_s1_1():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    c = g.canonical_clifford()
    assert c is not None
    assert cirq.unitary(c) == pytest.approx(cirq.unitary(g))
    assert c.x_exponent == pytest.approx(0.5)
    assert c.z_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(0.5)

def test_canonical_clifford_swapped_args_unitary_s1_53_s1_2():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.5)
    c = g.canonical_clifford()
    assert c is not None
    assert cirq.unitary(c) == pytest.approx(cirq.unitary(g))
