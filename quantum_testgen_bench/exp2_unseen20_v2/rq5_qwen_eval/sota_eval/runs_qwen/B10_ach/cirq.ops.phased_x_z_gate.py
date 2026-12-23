# === Segment 0 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_init_stores_exponents_s0_1_s0_1_s0_1():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.75

def test_init_with_sympy_symbols_s0_2_s0_2_s0_2():
    a, b, c = sympy.symbols('a b c')
    g = PhasedXZGate(x_exponent=a, z_exponent=b, axis_phase_exponent=c)
    assert g.x_exponent == a
    assert g.z_exponent == b
    assert g.axis_phase_exponent == c

def test_init_requires_keyword_args_s0_3_s0_3_s0_3():
    with pytest.raises(TypeError):
        PhasedXZGate(0.5, 0.25, 0.75)

def test_num_qubits_s0_4_s0_4_s0_4():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.num_qubits(g) == 1

def test_value_equality_identical_s0_5_s0_5_s0_5():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g1 == g2

def test_value_equality_different_s0_6_s0_6_s0_6():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.5)
    assert g1 != g2

def test_value_equality_modulo_2_s0_7_s0_7_s0_7():
    """Gates that differ by a full period (2) should be equal."""
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=2.5, z_exponent=2.0, axis_phase_exponent=2.0)
    assert g1 == g2

def test_value_equality_negative_x_s0_8_s0_8_s0_8():
    """Negative x_exponent is folded via canonical form."""
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=1.0)
    assert g1 == g2

def test_value_equality_parameterized_s0_9_s0_9_s0_9():
    a = sympy.Symbol('a')
    g1 = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g1 == g2

def test_value_equality_parameterized_different_s0_10_s0_10_s0_10():
    a = sympy.Symbol('a')
    b = sympy.Symbol('b')
    g1 = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=b, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g1 != g2

def test_unitary_identity_s0_11_s0_11_s0_11():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    np.testing.assert_allclose(cirq.unitary(g), np.eye(2), atol=1e-10)

def test_unitary_x_gate_s0_12_s0_12_s0_12():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    np.testing.assert_allclose(cirq.unitary(g), np.array([[0, 1], [1, 0]]), atol=1e-10)

def test_unitary_z_gate_s0_13_s0_13_s0_13():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    expected = np.array([[1, 0], [0, 1j ** 2]])
    np.testing.assert_allclose(cirq.unitary(g), expected, atol=1e-10)

def test_unitary_half_x_s0_14_s0_14_s0_14():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    assert u.shape == (2, 2)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)

def test_unitary_is_none_when_parameterized_s0_15_s0_15_s0_15():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.unitary(g, default=None) is None

def test_has_unitary_s0_16_s0_16_s0_16():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.has_unitary(g)

def test_has_unitary_false_when_parameterized_s0_17_s0_17_s0_17():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not cirq.has_unitary(g)

def test_from_matrix_identity_s0_18_s0_18_s0_18():
    g = PhasedXZGate.from_matrix(np.eye(2))
    np.testing.assert_allclose(cirq.unitary(g), np.eye(2), atol=1e-10)

def test_from_matrix_roundtrip_s0_19_s0_19_s0_19():
    original = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.4)
    mat = cirq.unitary(original)
    reconstructed = PhasedXZGate.from_matrix(mat)
    np.testing.assert_allclose(cirq.unitary(reconstructed), mat, atol=1e-10)

def test_from_matrix_x_gate_s0_20_s0_20_s0_20():
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    g = PhasedXZGate.from_matrix(x_mat)
    np.testing.assert_allclose(cirq.unitary(g), x_mat, atol=1e-10)

def test_from_zyz_exponents_s0_21_s0_21_s0_21():
    g = PhasedXZGate.from_zyz_exponents(z0=0.0, y=1.0, z1=0.0)
    assert g.x_exponent == 1.0
    assert g.z_exponent == 0.0
    assert g.axis_phase_exponent == 0.5

def test_from_zyz_exponents_nonzero_s0_22_s0_22_s0_22():
    g = PhasedXZGate.from_zyz_exponents(z0=0.25, y=0.5, z1=0.75)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 1.0
    assert g.axis_phase_exponent == 0.25

def test_from_zyz_angles_s0_23_s0_23_s0_23():
    g = PhasedXZGate.from_zyz_angles(z0_rad=0.0, y_rad=np.pi, z1_rad=0.0)
    assert g.x_exponent == pytest.approx(1.0)
    assert g.z_exponent == pytest.approx(0.0)
    assert g.axis_phase_exponent == pytest.approx(0.5)

def test_from_zyz_angles_roundtrip_s0_24_s0_24_s0_24():
    g = PhasedXZGate.from_zyz_angles(z0_rad=0.3, y_rad=0.7, z1_rad=0.5)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)

def test_with_z_exponent_s0_25_s0_25_s0_25():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = g.with_z_exponent(0.5)
    assert g2.x_exponent == 0.5
    assert g2.z_exponent == 0.5
    assert g2.axis_phase_exponent == 0.75

def test_pow_one_s0_26_s0_26_s0_26():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g ** 1 is g

def test_pow_negative_one_s0_27_s0_27_s0_27():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g_inv = g ** (-1)
    assert isinstance(g_inv, PhasedXZGate)
    assert g_inv.x_exponent == -0.5
    assert g_inv.z_exponent == -0.25
    assert g_inv.axis_phase_exponent == 0.25 + 0.75

def test_pow_other_returns_not_implemented_s0_28_s0_28_s0_28():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g.__pow__(0.5) is NotImplemented

def test_pow_negative_one_inverse_unitary_s0_29_s0_29_s0_29():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.4)
    g_inv = g ** (-1)
    product = cirq.unitary(g) @ cirq.unitary(g_inv)
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_is_parameterized_false_s0_30_s0_30_s0_30():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert cirq.is_parameterized(g) is False

def test_is_parameterized_true_s0_31_s0_31_s0_31():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.is_parameterized(g) is True

def test_parameter_names_s0_32_s0_32_s0_32():
    a = sympy.Symbol('a')
    b = sympy.Symbol('b')
    g = PhasedXZGate(x_exponent=a, z_exponent=b, axis_phase_exponent=0.0)
    assert cirq.parameter_names(g) == {'a', 'b'}

def test_resolve_parameters_s0_33_s0_33_s0_33():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    resolved = cirq.resolve_parameters(g, {'a': 0.5})
    assert resolved.x_exponent == 0.5
    assert not cirq.is_parameterized(resolved)

def test_resolve_parameters_all_s0_34_s0_34_s0_34():
    a, b, c = sympy.symbols('a b c')
    g = PhasedXZGate(x_exponent=a, z_exponent=b, axis_phase_exponent=c)
    resolved = cirq.resolve_parameters(g, {'a': 0.1, 'b': 0.2, 'c': 0.3})
    assert resolved.x_exponent == pytest.approx(0.1)
    assert resolved.z_exponent == pytest.approx(0.2)
    assert resolved.axis_phase_exponent == pytest.approx(0.3)

def test_phase_by_s0_35_s0_35_s0_35():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = cirq.phase_by(g, 0.25, 0)
    assert isinstance(g2, PhasedXZGate)
    assert g2.axis_phase_exponent == pytest.approx(0.75 + 0.5)
    assert g2.x_exponent == 0.5
    assert g2.z_exponent == 0.25

def test_decompose_unitary_matches_s0_36_s0_36_s0_36():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.4)
    circuit = cirq.Circuit(g.on(q))
    decomposed = cirq.Circuit(cirq.decompose_once(circuit))
    np.testing.assert_allclose(cirq.unitary(circuit), cirq.unitary(decomposed), atol=1e-10)

def test_pauli_expansion_identity_s0_37_s0_37_s0_37():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    expansion = cirq.pauli_expansion(g)
    assert expansion['I'] == pytest.approx(1.0)
    assert expansion['X'] == pytest.approx(0.0, abs=1e-10)
    assert expansion['Y'] == pytest.approx(0.0, abs=1e-10)
    assert expansion['Z'] == pytest.approx(0.0, abs=1e-10)

def test_pauli_expansion_x_gate_s0_38_s0_38_s0_38():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    expansion = cirq.pauli_expansion(g)
    assert expansion['I'] == pytest.approx(0.0, abs=1e-10)
    assert abs(expansion['X']) == pytest.approx(1.0, abs=1e-10)

def test_pauli_expansion_parameterized_s0_39_s0_39_s0_39():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.pauli_expansion(g, default=None) is None

def test_circuit_diagram_info_s0_40_s0_40_s0_40():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    info = cirq.circuit_diagram_info(g)
    assert 'PhXZ' in info.wire_symbols[0]
    assert '0.5' in info.wire_symbols[0]

def test_str_s0_41_s0_41_s0_41():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    s = str(g)
    assert 'PhXZ' in s

def test_repr_s0_42_s0_42_s0_42():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    r = repr(g)
    assert 'cirq.PhasedXZGate' in r
    assert '0.5' in r
    assert '0.25' in r
    assert '0.75' in r

def test_repr_roundtrip_s0_43_s0_43_s0_43():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = eval(repr(g))
    assert g == g2

def test_json_roundtrip_s0_44_s0_44_s0_44():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    serialized = cirq.to_json(g)
    g2 = cirq.read_json(json_text=serialized)
    assert g == g2

def test_json_dict_s0_45_s0_45_s0_45():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.5
    assert d['z_exponent'] == 0.25
    assert d['axis_phase_exponent'] == 0.75

def test_has_stabilizer_effect_identity_s0_46_s0_46_s0_46():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_x_s0_47_s0_47_s0_47():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_hadamard_s0_48_s0_48_s0_48():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_non_clifford_s0_49_s0_49_s0_49():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is False

def test_has_stabilizer_effect_parameterized_s0_50_s0_50_s0_50():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is False

def test_canonical_clifford_already_canonical_s0_51_s0_51_s0_51():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = g.canonical_clifford()
    assert result == g

def test_canonical_clifford_non_clifford_s0_52_s0_52_s0_52():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is None

def test_canonical_clifford_x_gate_s0_53_s0_53_s0_53():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = g.canonical_clifford()
    assert result is not None
    assert result.x_exponent == 1.0

def test_canonical_xza_mod_2_basic_s0_54_s0_54_s0_54():
    x, z, a = _canonical_xza_mod_2(0.5, 0.25, 0.75)
    assert x == 0.5
    assert z == 0.25
    assert a == 0.75

def test_canonical_xza_mod_2_negative_x_s0_55_s0_55_s0_55():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == 0.5
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_zero_s0_56_s0_56_s0_56():
    x, z, a = _canonical_xza_mod_2(0.0, 0.5, 0.75)
    assert x == 0.0
    assert a == 0.0

def test_canonical_xza_mod_2_x_gt_1_s0_57_s0_57_s0_57():
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == 0.5
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x1_z_nonzero_s0_58_s0_58_s0_58():
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.25)

def test_clifford_params_is_frozenset_s0_59_s0_59_s0_59():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params

def test_qasm_s0_60_s0_60_s0_60():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    circuit = cirq.Circuit(g.on(q))
    qasm_str = cirq.qasm(circuit)
    assert 'u3' in qasm_str.lower() or 'u1' in qasm_str.lower() or 'u(' in qasm_str.lower()

@pytest.mark.parametrize('x,z,a', [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.3, 0.7, 0.2), (1.0, 1.0, 0.0)])
def test_unitary_matches_decomposition_s0_61_s0_61_s0_61(x, z, a):
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    circuit = cirq.Circuit(g.on(q))
    decomposed = cirq.Circuit(cirq.decompose_once(circuit))
    np.testing.assert_allclose(cirq.unitary(circuit), cirq.unitary(decomposed), atol=1e-10)
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_init_stores_exponents_s1_1_s0_62_s0_62():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.75

def test_init_with_zero_exponents_s1_2_s0_63_s0_63():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.x_exponent == 0.0
    assert g.z_exponent == 0.0
    assert g.axis_phase_exponent == 0.0

def test_init_with_negative_exponents_s1_3_s0_64_s0_64():
    g = PhasedXZGate(x_exponent=-0.5, z_exponent=-1.0, axis_phase_exponent=-0.25)
    assert g.x_exponent == -0.5
    assert g.z_exponent == -1.0
    assert g.axis_phase_exponent == -0.25

def test_init_with_sympy_symbols_s1_4_s0_65_s0_65():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.25)
    assert g.x_exponent == t
    assert g.z_exponent == 0.5
    assert g.axis_phase_exponent == 0.25

def test_from_zyz_angles_zero_s1_5_s0_66_s0_66():
    g = PhasedXZGate.from_zyz_angles(0.0, 0.0, 0.0)
    assert g.x_exponent == 0.0
    assert g.z_exponent == 0.0
    assert g.axis_phase_exponent == 0.5

def test_from_zyz_angles_pi_s1_6_s0_67_s0_67():
    g = PhasedXZGate.from_zyz_angles(math.pi, 0.0, math.pi)
    assert g.x_exponent == 0.0
    assert g.z_exponent == pytest.approx(2.0)
    assert g.axis_phase_exponent == pytest.approx(-1.0 + 0.5)

def test_from_zyz_exponents_basic_s1_7_s0_68_s0_68():
    g = PhasedXZGate.from_zyz_exponents(z0=0.25, y=0.5, z1=0.75)
    assert g.x_exponent == 0.5
    assert g.z_exponent == pytest.approx(1.0)
    assert g.axis_phase_exponent == pytest.approx(-0.25 + 0.5)

def test_from_zyz_exponents_all_zero_s1_8_s0_69_s0_69():
    g = PhasedXZGate.from_zyz_exponents(z0=0.0, y=0.0, z1=0.0)
    assert g.x_exponent == 0.0
    assert g.z_exponent == 0.0
    assert g.axis_phase_exponent == 0.5

def test_from_matrix_identity_s1_9_s0_70_s0_70():
    mat = np.eye(2, dtype=complex)
    g = PhasedXZGate.from_matrix(mat)
    u = g._unitary_()
    np.testing.assert_allclose(u, mat, atol=1e-10)

def test_from_matrix_x_gate_s1_10_s0_71_s0_71():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    g = PhasedXZGate.from_matrix(mat)
    u = g._unitary_()
    np.testing.assert_allclose(u, mat, atol=1e-10)

def test_from_matrix_z_gate_s1_11_s0_72_s0_72():
    mat = np.array([[1, 0], [0, -1]], dtype=complex)
    g = PhasedXZGate.from_matrix(mat)
    u = g._unitary_()
    np.testing.assert_allclose(u, mat, atol=1e-10)

def test_with_z_exponent_s1_12_s0_73_s0_73():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = g.with_z_exponent(1.0)
    assert g2.x_exponent == 0.5
    assert g2.z_exponent == 1.0
    assert g2.axis_phase_exponent == 0.75

def test_with_z_exponent_preserves_other_fields_s1_13_s0_74_s0_74():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    g2 = g.with_z_exponent(0.0)
    assert g2.x_exponent == 0.3
    assert g2.axis_phase_exponent == 0.1

def test_num_qubits_s1_14_s0_75_s0_75():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    assert g._num_qubits_() == 1

def test_has_unitary_concrete_s1_15_s0_76_s0_76():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    assert g._has_unitary_() is True

def test_has_unitary_parameterized_s1_16_s0_77_s0_77():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.5)
    assert g._has_unitary_() is False

def test_unitary_returns_none_when_parameterized_s1_17_s0_78_s0_78():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.5)
    assert g._unitary_() is None

def test_unitary_is_unitary_matrix_s1_18_s0_79_s0_79():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    u = g._unitary_()
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)

def test_unitary_half_x_exponent_s1_19_s0_80_s0_80():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = g._unitary_()
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)

def test_unitary_x_exponent_one_s1_20_s0_81_s0_81():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = g._unitary_()
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)

def test_decompose_yields_three_ops_s1_21_s0_82_s0_82():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    ops_list = list(g._decompose_([q]))
    assert len(ops_list) == 3

def test_decompose_correct_structure_s1_22_s0_83_s0_83():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    ops_list = list(g._decompose_([q]))
    assert ops_list[0] == cirq.Z(q) ** (-0.75)
    assert ops_list[1] == cirq.X(q) ** 0.5
    assert ops_list[2] == cirq.Z(q) ** (0.75 + 0.25)

def test_pow_one_returns_self_s1_23_s0_84_s0_84():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g.__pow__(1) is g

def test_pow_negative_one_s1_24_s0_85_s0_85():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    inv = g.__pow__(-1)
    assert inv.x_exponent == -0.5
    assert inv.z_exponent == -0.25
    assert inv.axis_phase_exponent == pytest.approx(0.25 + 0.75)

def test_pow_other_returns_not_implemented_s1_25_s0_86_s0_86():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g.__pow__(2) is NotImplemented
    assert g.__pow__(0.5) is NotImplemented
    assert g.__pow__(0) is NotImplemented

def test_is_parameterized_false_s1_26_s0_87_s0_87():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g._is_parameterized_() is False

def test_is_parameterized_true_x_s1_27_s0_88_s0_88():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g._is_parameterized_() is True

def test_is_parameterized_true_z_s1_28_s0_89_s0_89():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.75)
    assert g._is_parameterized_() is True

def test_is_parameterized_true_axis_s1_29_s0_90_s0_90():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=t)
    assert g._is_parameterized_() is True

def test_parameter_names_all_concrete_s1_30_s0_91_s0_91():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g._parameter_names_() == set()

def test_parameter_names_with_symbols_s1_31_s0_92_s0_92():
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    g = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.5)
    assert g._parameter_names_() == {'t', 's'}

def test_resolve_parameters_concrete_s1_32_s0_93_s0_93():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    resolver = cirq.ParamResolver({})
    resolved = g._resolve_parameters_(resolver, False)
    assert resolved.x_exponent == 0.5
    assert resolved.z_exponent == 0.25
    assert resolved.axis_phase_exponent == 0.75

def test_resolve_parameters_with_symbol_s1_33_s0_94_s0_94():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    resolver = cirq.ParamResolver({'t': 0.3})
    resolved = g._resolve_parameters_(resolver, False)
    assert resolved.x_exponent == pytest.approx(0.3)

def test_resolve_parameters_complex_raises_s1_34_s0_95_s0_95():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    resolver = cirq.ParamResolver({'t': complex(1, 2)})
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(resolver, False)

def test_resolve_parameters_complex_z_raises_s1_35_s0_96_s0_96():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.75)
    resolver = cirq.ParamResolver({'t': complex(0, 3)})
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(resolver, False)

def test_resolve_parameters_complex_axis_raises_s1_36_s0_97_s0_97():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({'t': complex(1, 1)})
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(resolver, False)

def test_resolve_parameters_numpy_real_to_float_s1_37_s0_98_s0_98():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    resolver = cirq.ParamResolver({'t': np.float64(0.4)})
    resolved = g._resolve_parameters_(resolver, False)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == pytest.approx(0.4)

def test_phase_by_s1_38_s0_99_s0_99():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = g._phase_by_(0.5, 0)
    assert g2.x_exponent == 0.5
    assert g2.z_exponent == 0.25
    assert g2.axis_phase_exponent == pytest.approx(0.75 + 1.0)

def test_phase_by_zero_s1_39_s0_100_s0_100():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = g._phase_by_(0.0, 0)
    assert g2.axis_phase_exponent == pytest.approx(0.75)

def test_phase_by_invalid_qubit_index_s1_40_s0_101_s0_101():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    with pytest.raises(AssertionError):
        g._phase_by_(0.5, 1)

def test_pauli_expansion_concrete_s1_41_s0_102_s0_102():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    expansion = g._pauli_expansion_()
    assert 'I' in expansion
    assert 'X' in expansion
    assert 'Y' in expansion
    assert 'Z' in expansion

def test_pauli_expansion_parameterized_s1_42_s0_103_s0_103():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g._pauli_expansion_() is NotImplemented

def test_circuit_diagram_info_s1_43_s0_104_s0_104():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    args = cirq.CircuitDiagramInfoArgs(known_qubits=(cirq.LineQubit(0),), known_qubit_count=1, use_unicode_characters=True, precision=3, label_map={})
    info = g._circuit_diagram_info_(args)
    assert 'PhXZ' in info
    assert '0.5' in info

def test_str_s1_44_s0_105_s0_105():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    s = str(g)
    assert 'PhXZ' in s

def test_repr_s1_45_s0_106_s0_106():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    r = repr(g)
    assert 'cirq.PhasedXZGate' in r
    assert '0.5' in r
    assert '0.25' in r
    assert '0.75' in r

def test_repr_with_sympy_s1_46_s0_107_s0_107():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    r = repr(g)
    assert 'cirq.PhasedXZGate' in r

def test_json_dict_s1_47_s0_108_s0_108():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.5
    assert d['z_exponent'] == 0.25
    assert d['axis_phase_exponent'] == 0.75

def test_json_roundtrip_s1_48_s0_109_s0_109():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    serialized = cirq.to_json(g)
    deserialized = cirq.read_json(json_text=serialized)
    assert deserialized == g

def test_has_stabilizer_effect_identity_s1_49_s0_110_s0_110():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_x_s1_50_s0_111_s0_111():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_z_s1_51_s0_112_s0_112():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_hadamard_s1_52_s0_113_s0_113():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_non_clifford_s1_53_s0_114_s0_114():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is False

def test_has_stabilizer_effect_parameterized_s1_54_s0_115_s0_115():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is False

def test_canonical_clifford_already_canonical_s1_55_s0_116_s0_116():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = g.canonical_clifford()
    assert result == g

def test_canonical_clifford_non_clifford_returns_none_s1_56_s0_117_s0_117():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is None

def test_canonical_clifford_parameterized_returns_none_s1_57_s0_118_s0_118():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is None

def test_canonical_clifford_x_half_s1_58_s0_119_s0_119():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    result = g.canonical_clifford()
    assert result is not None
    assert result.x_exponent == 0.5

def test_equality_same_params_s1_59_s0_120_s0_120():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g1 == g2

def test_equality_different_params_s1_60_s0_121_s0_121():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.3, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g1 != g2

def test_equality_canonical_equivalence_s1_61_s0_122_s0_122():
    g1 = PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.0)
    assert g1 == g2

def test_equality_parameterized_same_symbol_s1_62_s0_123_s0_123():
    t = sympy.Symbol('t')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g1 == g2

def test_equality_parameterized_different_symbol_s1_63_s0_124_s0_124():
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=s, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g1 != g2

def test_canonical_xza_mod_2_x_zero_s1_64_s0_125_s0_125():
    x, z, a = _canonical_xza_mod_2(0.0, 0.5, 0.3)
    assert x == 0.0
    assert a == 0.0

def test_canonical_xza_mod_2_negative_x_s1_65_s0_126_s0_126():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_greater_than_one_s1_66_s0_127_s0_127():
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_one_with_z_s1_67_s0_128_s0_128():
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.25)

def test_canonical_xza_mod_2_z_modulo_s1_68_s0_129_s0_129():
    x, z, a = _canonical_xza_mod_2(0.0, 2.5, 0.0)
    assert z == pytest.approx(0.5)

def test_canonical_xza_mod_2_a_modulo_s1_69_s0_130_s0_130():
    x, z, a = _canonical_xza_mod_2(0.0, 0.0, 2.5)
    assert a == 0.0

def test_canonical_xza_mod_2_a_modulo_nonzero_x_s1_70_s0_131_s0_131():
    x, z, a = _canonical_xza_mod_2(0.5, 0.0, 2.5)
    assert a == pytest.approx(0.5)

def test_clifford_as_phasedzx_params_is_frozenset_s1_71_s0_132_s0_132():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params

def test_clifford_as_phasedzx_params_cached_s1_72_s0_133_s0_133():
    p1 = _clifford_as_phasedzx_params()
    p2 = _clifford_as_phasedzx_params()
    assert p1 is p2

def test_unitary_x_exponent_half_negative_s1_73_s0_134_s0_134():
    g = PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = g._unitary_()
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)

def test_unitary_x_exponent_integer_s1_74_s0_135_s0_135():
    g = PhasedXZGate(x_exponent=2.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = g._unitary_()
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)

def test_from_matrix_roundtrip_s1_75_s0_136_s0_136():
    original = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    u = original._unitary_()
    reconstructed = PhasedXZGate.from_matrix(u)
    u2 = reconstructed._unitary_()
    overlap = np.trace(u.conj().T @ u2)
    assert abs(abs(overlap) - 2.0) < 1e-08

def test_has_stabilizer_effect_sqrt_x_s1_76_s0_137_s0_137():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_sqrt_y_s1_77_s0_138_s0_138():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.5)
    assert g._has_stabilizer_effect_() is True

def test_canonical_clifford_rounds_near_clifford_s1_78_s0_139_s0_139():
    g = PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    result = g.canonical_clifford()
    assert result is not None
    assert result.x_exponent == pytest.approx(0.5, abs=1e-08)

def test_phase_by_negative_s1_79_s0_140_s0_140():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = g._phase_by_(-0.25, 0)
    assert g2.axis_phase_exponent == pytest.approx(0.75 - 0.5)

def test_pauli_expansion_identity_gate_s1_80_s0_141_s0_141():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    expansion = g._pauli_expansion_()
    assert expansion['I'] == pytest.approx(1.0, abs=1e-10)
    assert abs(expansion['X']) < 1e-10
    assert abs(expansion['Y']) < 1e-10
    assert abs(expansion['Z']) < 1e-10

def test_pauli_expansion_x_gate_s1_81_s0_142_s0_142():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    expansion = g._pauli_expansion_()
    assert abs(expansion['X'] - 1.0) < 1e-10 or abs(expansion['X'] + 1.0) < 1e-10
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_clifford_z_and_a_not_swapped_s1_1_s0_143():
    """Ensure canonical_clifford passes (x, z, a) in correct order to _canonical_xza_mod_2.
    
    With x=0.5, z=0.0, a=0.5 the original code calls _canonical_xza_mod_2(0.5, 0.0, 0.5)
    which returns (0.5, 0.0, 0.5) — matching the original exponents, so self is returned.
    The mutant calls _canonical_xza_mod_2(0.5, 0.5, 0.0) which returns (0.5, 0.5, 0.0),
    causing z and a to be swapped in the result.
    """
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.5)
    result = g.canonical_clifford()
    assert result is g
    assert result.z_exponent == 0.0
    assert result.axis_phase_exponent == 0.5

def test_canonical_clifford_z_a_swap_detected_s1_2_s0_144():
    """A gate with z=0.5 and a=0.0 should not have its z and a swapped during canonicalization."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.0)
    result = g.canonical_clifford()
    assert result is g
    assert result.z_exponent == 0.5
    assert result.axis_phase_exponent == 0.0

# === Segment 1 ===
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_axis_phase_exponent_exactly_one_s1_1():
    """When axis_phase_exponent is exactly 1.0, the canonical form should keep it as 1.0
    (since the canonical range is (-1, +1], not (-1, +1))."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.0)
    canonical = g._canonical()
    assert canonical.axis_phase_exponent == pytest.approx(1.0)
    assert canonical.x_exponent == pytest.approx(0.5)
    assert canonical.z_exponent == pytest.approx(0.0)
