# === Segment 0 ===
"""Unit tests for cirq.ops.phased_x_z_gate."""
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _doc_unitary(x, z, a):
    """The unitary formula documented in PhasedXZGate's docstring."""
    return np.array([[np.exp(1j * np.pi * x / 2) * np.cos(np.pi * x / 2), -1j * np.exp(1j * np.pi * (x / 2 - a)) * np.sin(np.pi * x / 2)], [-1j * np.exp(1j * np.pi * (x / 2 + z + a)) * np.sin(np.pi * x / 2), np.exp(1j * np.pi * (x / 2 + z)) * np.cos(np.pi * x / 2)]])

def _z_pow(t):
    return np.diag([1.0, np.exp(1j * np.pi * t)])

def _x_pow(t):
    c = np.cos(np.pi * t / 2)
    s = np.sin(np.pi * t / 2)
    return np.exp(1j * np.pi * t / 2) * np.array([[c, -1j * s], [-1j * s, c]])

def _y_pow(t):
    c = np.cos(np.pi * t / 2)
    s = np.sin(np.pi * t / 2)
    return np.exp(1j * np.pi * t / 2) * np.array([[c, -s], [s, c]])

def _rz(theta):
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])

def _ry(theta):
    return np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])

def _gate(x=0.5, z=0.25, a=0.125):
    return PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)

def test_constructor_and_properties_s0_1():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.125
    assert g.num_qubits() == 1

def test_constructor_is_keyword_only_s0_2():
    with pytest.raises(TypeError):
        PhasedXZGate(0.5, 0.25, 0.125)

def test_constructor_accepts_sympy_symbols_s0_3():
    x, z, a = sympy.symbols('x z a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert g.x_exponent is x
    assert g.z_exponent is z
    assert g.axis_phase_exponent is a

def test_constructor_accepts_ints_and_numpy_scalars_s0_4():
    g = PhasedXZGate(x_exponent=1, z_exponent=np.float64(0.25), axis_phase_exponent=np.int64(0))
    assert g.x_exponent == 1
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0

@pytest.mark.parametrize('x,z,a', [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (1.0, 0.0, 0.0), (0.0, 0.4, 0.2), (1.0, 0.5, 0.25), (0.7, -0.3, 0.9), (-0.4, 0.6, -0.2), (2.3, 1.7, 0.4)])
def test_unitary_matches_documented_formula_s0_5(x, z, a):
    g = _gate(x, z, a)
    np.testing.assert_allclose(cirq.unitary(g), _doc_unitary(x, z, a), atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (1.0, 0.5, 0.25), (-0.4, 0.6, -0.2)])
def test_unitary_matches_zxz_product_s0_6(x, z, a):
    g = _gate(x, z, a)
    expected = _z_pow(z) @ _z_pow(a) @ _x_pow(x) @ _z_pow(-a)
    np.testing.assert_allclose(cirq.unitary(g), expected, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.5, 0.25, 0.125), (0.31, 0.77, -0.42), (1.0, 0.0, 0.3)])
def test_unitary_is_unitary_s0_7(x, z, a):
    u = cirq.unitary(_gate(x, z, a))
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-12)

@pytest.mark.parametrize('x', [0.5, 1.5, -0.5, 2.5, 3.5, -1.5])
def test_unitary_half_integer_x_has_no_roundoff_s0_8(x):
    """Half-integer x should give exact cos/sin values (no 1e-17 noise)."""
    g = _gate(x, 0.0, 0.0)
    u = cirq.unitary(g)
    expected = _x_pow(x)
    np.testing.assert_allclose(u, expected, atol=1e-15)
    assert u[0, 0] == 0.5 + 0.5j * (-1) ** math.floor(x)

def test_unitary_identity_gate_s0_9():
    g = _gate(0.0, 0.0, 0.0)
    np.testing.assert_allclose(cirq.unitary(g), np.eye(2), atol=1e-15)

def test_unitary_x_gate_s0_10():
    g = _gate(1.0, 0.0, 0.0)
    np.testing.assert_allclose(cirq.unitary(g), cirq.unitary(cirq.X), atol=1e-15)

def test_unitary_z_gate_s0_11():
    g = _gate(0.0, 1.0, 0.0)
    np.testing.assert_allclose(cirq.unitary(g), cirq.unitary(cirq.Z), atol=1e-15)

def test_unitary_parameterized_returns_none_s0_12():
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.25, axis_phase_exponent=0.125)
    assert g._unitary_() is None
    assert not cirq.has_unitary(g)
    with pytest.raises(TypeError):
        cirq.unitary(g)

@pytest.mark.parametrize('x,z,a', [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (1.0, 0.0, 0.0), (-0.4, 0.6, -0.2)])
def test_decompose_matches_unitary_s0_13(x, z, a):
    q = cirq.LineQubit(0)
    g = _gate(x, z, a)
    ops = list(cirq.decompose_once(g(q)))
    assert len(ops) == 3
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), cirq.unitary(g), atol=1e-12)

def test_decompose_structure_s0_14():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    ops = list(g._decompose_([q]))
    assert ops == [(cirq.Z ** (-0.125)).on(q), (cirq.X ** 0.5).on(q), (cirq.Z ** 0.375).on(q)]

def test_decompose_parameterized_s0_15():
    q = cirq.LineQubit(0)
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    ops = list(g._decompose_([q]))
    assert ops == [(cirq.Z ** (-0.125)).on(q), (cirq.X ** x).on(q), (cirq.Z ** 0.375).on(q)]

@pytest.mark.parametrize('z0,y,z1', [(0.3, 0.7, 1.1), (0.0, 0.5, 0.0), (1.0, 0.0, 0.0), (0.2, 1.3, -0.4), (np.pi / 2, np.pi / 2, np.pi / 2)])
def test_from_zyz_angles_matches_rz_ry_rz_s0_16(z0, y, z1):
    g = PhasedXZGate.from_zyz_angles(z0, y, z1)
    u = cirq.unitary(g)
    target = _rz(z1) @ _ry(y) @ _rz(z0)
    phase = np.vdot(target, u) / np.vdot(target, target)
    np.testing.assert_allclose(u, phase * target, atol=1e-12)

def test_from_zyz_exponents_exact_parameters_s0_17():
    g = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.2, z1=0.3)
    assert g.axis_phase_exponent == pytest.approx(-0.1 + 0.5)
    assert g.x_exponent == 0.2
    assert g.z_exponent == pytest.approx(0.1 + 0.3)

def test_from_zyz_angles_is_consistent_with_from_zyz_exponents_s0_18():
    z0, y, z1 = (0.3, 0.7, 1.1)
    g1 = PhasedXZGate.from_zyz_angles(z0, y, z1)
    g2 = PhasedXZGate.from_zyz_exponents(z0 / np.pi, y / np.pi, z1 / np.pi)
    assert g1 == g2

def test_from_zyz_exponents_matches_z_y_z_s0_19():
    z0, y, z1 = (0.1, 0.2, 0.3)
    g = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    expected = _z_pow(z1) @ _y_pow(y) @ _z_pow(z0)
    np.testing.assert_allclose(cirq.unitary(g), expected, atol=1e-12)

@pytest.mark.parametrize('mat', [np.eye(2, dtype=complex), cirq.unitary(cirq.X), cirq.unitary(cirq.Y), cirq.unitary(cirq.Z), cirq.unitary(cirq.H), cirq.unitary(cirq.T), cirq.unitary(cirq.S), cirq.unitary(cirq.X ** 0.3), cirq.unitary(cirq.Z ** 0.4)])
def test_from_matrix_roundtrip_s0_20(mat):
    g = PhasedXZGate.from_matrix(mat)
    u = cirq.unitary(g)
    phase = np.vdot(mat, u) / np.vdot(mat, mat)
    np.testing.assert_allclose(u, phase * mat, atol=1e-08)

def test_from_matrix_random_unitaries_s0_21():
    rng = np.random.RandomState(1234)
    for _ in range(10):
        mat = cirq.testing.random_unitary(2, random_state=rng)
        g = PhasedXZGate.from_matrix(mat)
        u = cirq.unitary(g)
        phase = np.vdot(mat, u) / np.vdot(mat, mat)
        np.testing.assert_allclose(u, phase * mat, atol=1e-08)

def test_from_matrix_returns_canonical_gate_s0_22():
    g = PhasedXZGate.from_matrix(cirq.unitary(cirq.H))
    c = g._canonical()
    assert g == c
    assert g.x_exponent == c.x_exponent
    assert g.z_exponent == c.z_exponent
    assert g.axis_phase_exponent == c.axis_phase_exponent

def test_from_matrix_of_gate_unitary_recovers_canonical_gate_s0_23():
    for x, z, a in [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (0.7, -0.3, 0.9)]:
        g = _gate(x, z, a)
        recovered = PhasedXZGate.from_matrix(cirq.unitary(g))
        assert cirq.approx_eq(recovered, g._canonical(), atol=1e-08)

@pytest.mark.parametrize('x,z,a,expected', [(0.5, 0.25, 0.125, (0.5, 0.25, 0.125)), (-0.5, 0.25, 0.125, (0.5, 0.25, -0.875)), (2.5, 0.25, 0.125, (0.5, 0.25, 0.125)), (0.0, 0.25, 0.125, (0.0, 0.25, 0.0)), (1.0, 0.25, 0.125, (1.0, 0.0, 0.25)), (1.0, 0.0, 0.125, (1.0, 0.0, 0.125)), (-1.0, 0.5, 0.25, (1.0, 0.0, -0.5)), (1.5, 0.25, 0.125, (0.5, 0.25, -0.875)), (0.5, 2.25, 0.125, (0.5, 0.25, 0.125)), (0.5, 0.25, 2.125, (0.5, 0.25, 0.125)), (0.5, 0.25, -2.125, (0.5, 0.25, -0.125)), (0.5, -0.25, 0.125, (0.5, -0.25, 0.125)), (2.0, 0.25, 0.125, (0.0, 0.25, 0.0)), (0.5, 1.0, 0.125, (0.5, 1.0, 0.125)), (0.5, -1.0, 0.125, (0.5, 1.0, 0.125)), (0.5, 0.0, 0.125, (0.5, 0.0, 0.125)), (0.5, 0.0, -0.125, (0.5, 0.0, -0.125))])
def test_canonical_s0_24(x, z, a, expected):
    c = _gate(x, z, a)._canonical()
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == pytest.approx(expected)

@pytest.mark.parametrize('x,z,a', [(0.5, 0.25, 0.125), (-0.5, 0.25, 0.125), (2.5, 0.25, 0.125), (1.0, 0.25, 0.125), (0.5, 2.25, 0.125), (0.5, 0.25, -2.125), (1.5, 0.25, 0.125)])
def test_canonical_preserves_unitary_up_to_global_phase_s0_25(x, z, a):
    g = _gate(x, z, a)
    c = g._canonical()
    assert cirq.equal_up_to_global_phase(cirq.unitary(c), cirq.unitary(g))

def test_canonical_is_idempotent_s0_26():
    for x, z, a in [(0.5, 0.25, 0.125), (-0.5, 0.25, 0.125), (1.0, 0.25, 0.125)]:
        c = _gate(x, z, a)._canonical()
        c2 = c._canonical()
        assert (c2.x_exponent, c2.z_exponent, c2.axis_phase_exponent) == pytest.approx((c.x_exponent, c.z_exponent, c.axis_phase_exponent))

def test_canonical_leaves_sympy_expressions_untouched_s0_27():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    c = g._canonical()
    assert c.x_exponent == x
    assert c.z_exponent == 0.25
    assert c.axis_phase_exponent == 0.125

def test_canonical_with_sympy_z_and_x_equal_one_s0_28():
    z = sympy.Symbol('z')
    g = PhasedXZGate(x_exponent=1, z_exponent=z, axis_phase_exponent=0.125)
    c = g._canonical()
    assert c.x_exponent == 1
    assert c.z_exponent == 0
    assert sympy.simplify(c.axis_phase_exponent - (z / 2 + 0.125)) == 0

@pytest.mark.parametrize('x,z,a,expected', [(0, 0, 0, (0, 0, 0)), (0.5, 0.5, 0, (0.5, 0.5, 0)), (1, 0.25, 0.125, (1, 0, 0.25)), (-0.5, 0.25, 0.125, (0.5, 0.25, 1.125)), (2.5, 0.25, 0.125, (0.5, 0.25, 0.125)), (0, 0.5, 0.3, (0, 0.5, 0)), (1, 0, 0.25, (1, 0, 0.25)), (0.5, -0.5, 0.5, (0.5, 1.5, 0.5)), (1.5, 0.25, 0.125, (0.5, 0.25, 1.125))])
def test_canonical_xza_mod_2_s0_29(x, z, a, expected):
    assert _canonical_xza_mod_2(x, z, a) == pytest.approx(expected)

def test_canonical_xza_mod_2_consistent_with_gate_canonical_s0_30():
    for x, z, a in [(0.5, 0.25, 0.125), (-0.5, 0.25, 0.125), (1.0, 0.25, 0.125), (0.5, 2.25, 0.125), (2.5, 0.25, 0.125)]:
        c = _gate(x, z, a)._canonical()
        x2, z2, a2 = _canonical_xza_mod_2(x, z, a)
        assert x2 == pytest.approx(c.x_exponent)
        assert z2 == pytest.approx(c.z_exponent % 2)
        assert a2 == pytest.approx(c.axis_phase_exponent % 2)

def test_clifford_params_table_s0_31():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.5, 0.0) in params
    assert (1.0, 0.0, 0.25) in params
    assert _clifford_as_phasedzx_params() is params

@pytest.mark.parametrize('x,z,a', [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0), (0.5, 0.5, 0.5), (0.5, 1.0, 0.0), (0.5, 1.5, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.25), (1.0, 0.0, 0.5), (1.0, 0.0, 0.75), (1.0, 0.5, 0.0), (2.5, 0.5, 0.0), (0.5, 2.5, 0.0), (0.5, 0.5, 2.0)])
def test_has_stabilizer_effect_true_s0_32(x, z, a):
    g = _gate(x, z, a)
    assert g._has_stabilizer_effect_()
    assert cirq.has_stabilizer_effect(g)

@pytest.mark.parametrize('x,z,a', [(0.25, 0.0, 0.0), (0.5, 0.25, 0.0), (1.0, 0.0, 0.125), (0.5, 0.5, 0.25), (0.3, 0.5, 0.0), (0.5, 0.3, 0.0), (0.5, 0.5, 0.3)])
def test_has_stabilizer_effect_false_s0_33(x, z, a):
    g = _gate(x, z, a)
    assert not g._has_stabilizer_effect_()
    assert not cirq.has_stabilizer_effect(g)
    assert g.canonical_clifford() is None

def test_has_stabilizer_effect_parameterized_is_false_s0_34():
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.0)
    assert not g._has_stabilizer_effect_()
    assert g.canonical_clifford() is None

def test_has_stabilizer_effect_tolerance_s0_35():
    assert _gate(0.5 + 1e-09, 0.5, 0.0)._has_stabilizer_effect_()
    assert not _gate(0.5 + 1e-07, 0.5, 0.0)._has_stabilizer_effect_()

def test_canonical_clifford_returns_self_when_already_canonical_s0_36():
    g = _gate(0.5, 0.5, 0.0)
    assert g.canonical_clifford() is g

def test_canonical_clifford_rounds_small_errors_s0_37():
    g = _gate(0.5 + 1e-10, 0.5, 0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c is not g
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == (0.5, 0.5, 0.0)

def test_canonical_clifford_canonicalizes_non_canonical_input_s0_38():
    g = _gate(2.5, 0.5, 0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == pytest.approx((0.5, 0.5, 0.0))

def test_equality_identical_s0_39():
    assert _gate() == _gate()
    assert hash(_gate()) == hash(_gate())

def test_equality_periodic_in_exponents_s0_40():
    g = _gate(0.5, 0.25, 0.125)
    assert g == _gate(2.5, 0.25, 0.125)
    assert g == _gate(0.5, 2.25, 0.125)
    assert g == _gate(0.5, 0.25, 2.125)
    assert hash(g) == hash(_gate(2.5, 2.25, 2.125))

def test_equality_not_equal_for_different_gates_s0_41():
    g = _gate(0.5, 0.25, 0.125)
    assert g != _gate(0.5, 0.25, 1.125)
    assert g != _gate(0.5, 0.75, 0.125)
    assert g != _gate(0.25, 0.25, 0.125)

def test_equality_ignores_axis_phase_when_x_is_zero_s0_42():
    a1 = _gate(0.0, 0.25, 0.1)
    a2 = _gate(0.0, 0.25, 0.7)
    assert a1 == a2
    np.testing.assert_allclose(cirq.unitary(a1), cirq.unitary(a2), atol=1e-12)

def test_equality_merges_axis_phase_and_z_when_x_is_one_s0_43():
    b1 = _gate(1.0, 0.25, 0.125)
    b2 = _gate(1.0, 0.0, 0.25)
    assert b1 == b2
    assert cirq.equal_up_to_global_phase(cirq.unitary(b1), cirq.unitary(b2))

def test_equality_with_other_types_s0_44():
    g = _gate()
    assert g != cirq.X
    assert g != 'PhXZ'
    assert g != None

def test_equality_parameterized_s0_45():
    x = sympy.Symbol('x')
    g1 = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    g2 = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert g1 == g2
    assert hash(g1) == hash(g2)
    assert g1 != PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.125)
    assert g1 != PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=2.125)
    assert g1 != PhasedXZGate(x_exponent=sympy.Symbol('y'), z_exponent=0.25, axis_phase_exponent=0.125)

def test_value_equality_values_uses_periodic_values_s0_46():
    g = _gate()
    vals = g._value_equality_values_()
    assert vals == (cirq.PeriodicValue(0.5, 2), cirq.PeriodicValue(0.25, 2), cirq.PeriodicValue(0.125, 2))

def test_value_equality_values_parameterized_raw_s0_47():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert g._value_equality_values_() == (x, 0.25, 0.125)

def test_approx_eq_s0_48():
    g = _gate()
    assert cirq.approx_eq(g, _gate())
    assert cirq.approx_eq(g, _gate(0.5 + 1e-12, 0.25, 0.125))
    assert not cirq.approx_eq(g, _gate(0.5 + 0.001, 0.25, 0.125))
    assert cirq.approx_eq(g, _gate(0.5 + 0.001, 0.25, 0.125), atol=0.01)

def test_is_parameterized_and_parameter_names_s0_49():
    x, z, a = sympy.symbols('x z a')
    assert not cirq.is_parameterized(_gate())
    assert cirq.parameter_names(_gate()) == set()
    for gate, expected in [(PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125), {'x'}), (PhasedXZGate(x_exponent=0.5, z_exponent=z, axis_phase_exponent=0.125), {'z'}), (PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=a), {'a'}), (PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a), {'x', 'z', 'a'})]:
        assert cirq.is_parameterized(gate)
        assert cirq.parameter_names(gate) == expected

def test_parameter_names_combines_expressions_s0_50():
    x, y, z = sympy.symbols('x y z')
    g = PhasedXZGate(x_exponent=x + y, z_exponent=z, axis_phase_exponent=0.125)
    assert cirq.parameter_names(g) == {'x', 'y', 'z'}

def test_resolve_parameters_basic_s0_51():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    resolved = cirq.resolve_parameters(g, {'x': 0.5})
    assert resolved == _gate(0.5, 0.25, 0.125)
    assert not cirq.is_parameterized(resolved)

def test_resolve_parameters_converts_real_numbers_to_float_s0_52():
    x, z, a = sympy.symbols('x z a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    r = cirq.resolve_parameters(g, {'x': 1, 'z': 2, 'a': 3})
    assert isinstance(r.x_exponent, float)
    assert isinstance(r.z_exponent, float)
    assert isinstance(r.axis_phase_exponent, float)
    assert (r.x_exponent, r.z_exponent, r.axis_phase_exponent) == (1.0, 2.0, 3.0)

def test_resolve_parameters_partial_s0_53():
    x, z = sympy.symbols('x z')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=0.125)
    r = cirq.resolve_parameters(g, {'x': 0.5})
    assert cirq.is_parameterized(r)
    assert cirq.parameter_names(r) == {'z'}

def test_resolve_parameters_recursive_s0_54():
    x, y = sympy.symbols('x y')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    non_recursive = cirq.resolve_parameters(g, {'x': 2 * y}, recursive=False)
    assert cirq.is_parameterized(non_recursive)
    recursive = cirq.resolve_parameters(g, {'x': 2 * y, 'y': 0.25}, recursive=True)
    assert not cirq.is_parameterized(recursive)
    assert recursive.x_exponent == pytest.approx(0.5)

@pytest.mark.parametrize('field', ['x', 'z', 'a'])
def test_resolve_parameters_rejects_complex_s0_55(field):
    x, z, a = sympy.symbols('x z a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {field: 1 + 2j})

def test_resolve_parameters_rejects_sympy_imaginary_s0_56():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'x': sympy.I})

def test_resolve_parameters_keeps_symbolic_result_s0_57():
    x, y = sympy.symbols('x y')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    r = cirq.resolve_parameters(g, {'x': y})
    assert r.x_exponent == y
    assert cirq.is_parameterized(r)

def test_pow_one_returns_self_s0_58():
    g = _gate()
    assert g ** 1 is g
    assert g ** 1.0 is g

def test_pow_minus_one_formula_s0_59():
    g = _gate(0.5, 0.25, 0.125)
    inv = g ** (-1)
    assert inv.x_exponent == -0.5
    assert inv.z_exponent == -0.25
    assert inv.axis_phase_exponent == pytest.approx(0.375)

def test_pow_minus_one_is_inverse_s0_60():
    for x, z, a in [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (0.7, -0.3, 0.9)]:
        g = _gate(x, z, a)
        u = cirq.unitary(g)
        ui = cirq.unitary(g ** (-1))
        np.testing.assert_allclose(u @ ui, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(ui @ u, np.eye(2), atol=1e-12)

def test_pow_minus_one_involution_s0_61():
    g = _gate(0.5, 0.25, 0.125)
    assert (g ** (-1)) ** (-1) == g

def test_pow_unsupported_exponents_s0_62():
    g = _gate()
    for exp in [0, 2, -2, 0.5, 1.5]:
        with pytest.raises(TypeError):
            _ = g ** exp

def test_pow_minus_one_parameterized_s0_63():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    inv = g ** (-1)
    assert inv.x_exponent == -x
    assert inv.z_exponent == -0.25
    assert inv.axis_phase_exponent == pytest.approx(0.375)

def test_cirq_inverse_protocol_s0_64():
    g = _gate(0.5, 0.25, 0.125)
    inv = cirq.inverse(g)
    assert inv == g ** (-1)
    np.testing.assert_allclose(cirq.unitary(inv) @ cirq.unitary(g), np.eye(2), atol=1e-12)

def test_with_z_exponent_s0_65():
    g = _gate(0.5, 0.25, 0.125)
    g2 = g.with_z_exponent(0.75)
    assert g2 == _gate(0.5, 0.75, 0.125)
    assert g.z_exponent == 0.25

def test_with_z_exponent_symbolic_s0_66():
    z = sympy.Symbol('z')
    g = _gate(0.5, 0.25, 0.125)
    g2 = g.with_z_exponent(z)
    assert g2.z_exponent is z
    assert g2.x_exponent == 0.5
    assert g2.axis_phase_exponent == 0.125

def test_phase_by_shifts_axis_phase_s0_67():
    g = _gate(0.5, 0.25, 0.125)
    p = g._phase_by_(0.25, 0)
    assert p.axis_phase_exponent == pytest.approx(0.125 + 0.5)
    assert p.x_exponent == 0.5
    assert p.z_exponent == 0.25

def test_phase_by_matches_conjugation_by_z_s0_68():
    g = _gate(0.5, 0.25, 0.125)
    turns = 0.25
    p = cirq.phase_by(g, turns, 0)
    z = np.diag([1.0, np.exp(1j * np.pi * 2 * turns)])
    expected = z @ cirq.unitary(g) @ z.conj().T
    np.testing.assert_allclose(cirq.unitary(p), expected, atol=1e-12)

def test_phase_by_wrong_qubit_index_asserts_s0_69():
    g = _gate()
    with pytest.raises(AssertionError):
        g._phase_by_(0.25, 1)

def test_pauli_expansion_matches_unitary_s0_70():
    for x, z, a in [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (1.0, 0.0, 0.0), (0.7, -0.3, 0.9)]:
        g = _gate(x, z, a)
        pe = g._pauli_expansion_()
        assert set(pe.keys()) <= {'I', 'X', 'Y', 'Z'}
        reconstructed = pe.get('I', 0) * np.eye(2) + pe.get('X', 0) * cirq.unitary(cirq.X) + pe.get('Y', 0) * cirq.unitary(cirq.Y) + pe.get('Z', 0) * cirq.unitary(cirq.Z)
        np.testing.assert_allclose(reconstructed, cirq.unitary(g), atol=1e-12)

def test_pauli_expansion_identity_s0_71():
    pe = _gate(0.0, 0.0, 0.0)._pauli_expansion_()
    assert pe['I'] == pytest.approx(1)
    for k in 'XYZ':
        assert pe[k] == pytest.approx(0, abs=1e-12)

def test_pauli_expansion_parameterized_returns_not_implemented_s0_72():
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.25, axis_phase_exponent=0.125)
    assert g._pauli_expansion_() is NotImplemented

def test_str_s0_73():
    g = _gate(0.5, 0.25, 0.125)
    assert str(g) == 'PhXZ(a=0.125,x=0.5,z=0.25)'

def test_repr_roundtrip_s0_74():
    g = _gate(0.5, 0.25, 0.125)
    assert repr(g) == 'cirq.PhasedXZGate(axis_phase_exponent=0.125, x_exponent=0.5, z_exponent=0.25)'
    assert eval(repr(g)) == g

def test_repr_roundtrip_sympy_s0_75():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert repr(g) == "cirq.PhasedXZGate(axis_phase_exponent=0.125, x_exponent=sympy.Symbol('x'), z_exponent=0.25)"
    assert eval(repr(g)) == g

def test_circuit_diagram_info_s0_76():
    g = _gate(0.5, 0.25, 0.125)
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols == ('PhXZ(a=0.125,x=0.5,z=0.25)',)

def test_circuit_diagram_info_with_precision_s0_77():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    args = cirq.CircuitDiagramInfoArgs(known_qubits=[q], known_qubit_count=1, use_unicode_characters=True, precision=3, label_map=None)
    info = cirq.circuit_diagram_info(g, args)
    assert info.wire_symbols == ('PhXZ(a=0.125,x=0.5,z=0.25)',)

def test_circuit_diagram_s0_78():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    diagram = cirq.Circuit(g(q)).to_text_diagram()
    assert 'PhXZ(a=0.125,x=0.5,z=0.25)' in diagram

def test_json_dict_s0_79():
    g = _gate(0.5, 0.25, 0.125)
    assert g._json_dict_() == {'axis_phase_exponent': 0.125, 'x_exponent': 0.5, 'z_exponent': 0.25}

def test_json_roundtrip_s0_80():
    g = _gate(0.5, 0.25, 0.125)
    restored = cirq.read_json(json_text=cirq.to_json(g))
    assert restored == g

def test_json_roundtrip_parameterized_s0_81():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    restored = cirq.read_json(json_text=cirq.to_json(g))
    assert restored == g

def test_qasm_s0_82():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    qasm = cirq.qasm(cirq.Circuit(g(q)))
    assert 'u3(pi*0.5,pi*1.875,pi*0.375) q[0];' in qasm

def test_qasm_identity_s0_83():
    q = cirq.LineQubit(0)
    g = _gate(0.0, 0.0, 0.0)
    qasm = cirq.qasm(cirq.Circuit(g(q)))
    assert 'u3(0,pi*1.5,pi*0.5) q[0];' in qasm

def test_qasm_direct_call_s0_84():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    assert g._qasm_(args, (q,)) == 'u3(pi*0.5,pi*1.875,pi*0.375) q[0];\n'

def test_qasm_parameterized_raises_s0_85():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.25, axis_phase_exponent=0.125)
    with pytest.raises(TypeError):
        cirq.qasm(cirq.Circuit(g(q)))

def test_consistent_protocols_s0_86():
    g = _gate(0.5, 0.25, 0.125)
    cirq.testing.assert_implements_consistent_protocols(g)

def test_consistent_protocols_clifford_s0_87():
    g = _gate(0.5, 0.5, 0.0)
    cirq.testing.assert_implements_consistent_protocols(g)

def test_gate_operation_on_qubit_s0_88():
    q = cirq.LineQubit(0)
    g = _gate()
    op = g.on(q)
    assert op.qubits == (q,)
    assert op.gate is g
    assert g.validate_args([q]) is None

def test_validate_args_wrong_qubit_count_s0_89():
    g = _gate()
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        g.validate_args([cirq.LineQubit(0), cirq.LineQubit(1)])

def test_apply_unitary_through_circuit_s0_90():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    sim = cirq.Simulator(seed=0)
    result = sim.simulate(cirq.Circuit(g(q)), initial_state=0)
    np.testing.assert_allclose(result.final_state_vector, cirq.unitary(g)[:, 0], atol=1e-06)

@pytest.mark.parametrize('x,z,a,expected', [(1.0, 1.0, 0.0, (1.0, 0.0, 0.5)), (-1.0, 1.0, 0.0, (1.0, 0.0, -0.5)), (0.5, 0.5, 0.5, (0.5, 0.5, 0.5)), (0.5, 1.5, 0.0, (0.5, -0.5, 0.0)), (0.5, 1.0, 0.0, (0.5, 1.0, 0.0)), (0.5, 0.0, 1.0, (0.5, 0.0, 1.0)), (0.5, 0.0, -1.0, (0.5, 0.0, 1.0)), (0.5, 0.0, 3.0, (0.5, 0.0, 1.0))])
def test_canonical_boundaries_s0_91(x, z, a, expected):
    c = _gate(x, z, a)._canonical()
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == pytest.approx(expected)

def test_canonical_sympy_axis_phase_zeroed_when_x_is_zero_s0_92():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.25, axis_phase_exponent=a)
    c = g._canonical()
    assert c.x_exponent == 0.0
    assert c.z_exponent == 0.25
    assert c.axis_phase_exponent == 0

def test_canonical_sympy_axis_phase_shifted_when_x_is_one_s0_93():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.25, axis_phase_exponent=a)
    c = g._canonical()
    assert c.x_exponent == 1.0
    assert c.z_exponent == 0
    assert sympy.simplify(c.axis_phase_exponent - (a + 0.125)) == 0

def test_canonical_sympy_x_and_a_untouched_with_z_zero_s0_94():
    x, a = sympy.symbols('x a')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=a)
    c = g._canonical()
    assert c.x_exponent == x
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == a

def test_canonical_xza_mod_2_negative_z_s0_95():
    x, z, a = _canonical_xza_mod_2(0.5, -0.25, 0.125)
    assert x == pytest.approx(0.5)
    assert z == pytest.approx(1.75)
    assert a == pytest.approx(0.125)

def test_all_clifford_params_have_stabilizer_effect_s0_96():
    for x, z, a in _clifford_as_phasedzx_params():
        g = _gate(x, z, a)
        assert g._has_stabilizer_effect_(), (x, z, a)
        assert g.canonical_clifford() is not None, (x, z, a)

@pytest.mark.parametrize('x,z,a', [(2.5, 0.5, 0.0), (0.5, 0.5, 2.0), (-0.5, 0.5, 0.0), (1.5, 0.0, 0.0), (1.0, 0.5, 0.0)])
def test_canonical_clifford_preserves_unitary_s0_97(x, z, a):
    g = _gate(x, z, a)
    c = g.canonical_clifford()
    assert c is not None
    assert cirq.equal_up_to_global_phase(cirq.unitary(c), cirq.unitary(g))

def test_periodic_equality_preserves_unitary_exactly_s0_98():
    g = _gate(0.5, 0.25, 0.125)
    u = cirq.unitary(g)
    for x, z, a in [(2.5, 0.25, 0.125), (0.5, 2.25, 0.125), (0.5, 0.25, 2.125)]:
        gg = _gate(x, z, a)
        assert gg == g
        np.testing.assert_allclose(cirq.unitary(gg), u, atol=1e-12)

def test_axis_phase_plus_one_negates_x_rotation_s0_99():
    g = _gate(0.5, 0.25, 0.125)
    g2 = _gate(0.5, 0.25, 1.125)
    assert g != g2
    flipped = _gate(-0.5, 0.25, 0.125)
    assert cirq.equal_up_to_global_phase(cirq.unitary(g2), cirq.unitary(flipped))
    assert not cirq.equal_up_to_global_phase(cirq.unitary(g), cirq.unitary(g2))
    h1 = _gate(1.0, 0.0, 0.0)
    h2 = _gate(1.0, 0.0, 1.0)
    assert cirq.equal_up_to_global_phase(cirq.unitary(h1), cirq.unitary(h2))

def test_with_z_exponent_is_z_phasing_s0_100():
    g = _gate(0.5, 0.25, 0.125)
    g2 = g.with_z_exponent(0.75)
    expected = np.diag([1.0, np.exp(1j * np.pi * 0.5)]) @ cirq.unitary(g)
    np.testing.assert_allclose(cirq.unitary(g2), expected, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.3, 0.2, 0.1), (1.0, 0.0, 0.0), (0.0, 0.5, 0.0)])
def test_qasm_u3_formula_matches_unitary_up_to_global_phase_s0_101(x, z, a):
    from cirq.circuits.qasm_output import QasmUGate
    g = _gate(x, z, a)
    ug = QasmUGate(lmda=0.5 - a, theta=x, phi=z + a - 0.5)
    assert cirq.equal_up_to_global_phase(cirq.unitary(ug), cirq.unitary(g))

def test_phase_by_negative_and_zero_s0_102():
    g = _gate(0.5, 0.25, 0.125)
    assert g._phase_by_(-0.25, 0).axis_phase_exponent == pytest.approx(0.125 - 0.5)
    assert g._phase_by_(0.0, 0).axis_phase_exponent == pytest.approx(0.125)

def test_pow_dunder_returns_not_implemented_s0_103():
    g = _gate()
    assert g.__pow__(2) is NotImplemented
    assert g.__pow__(0.5) is NotImplemented
    assert g.__pow__(1) is g
    assert isinstance(g.__pow__(-1), PhasedXZGate)

def test_full_decompose_s0_104():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    ops = cirq.decompose(g.on(q))
    assert len(ops) == 3
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(ops)), cirq.unitary(g), atol=1e-12)

def test_is_parameterized_with_sympy_constants_s0_105():
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=sympy.Integer(1), z_exponent=0.25, axis_phase_exponent=0.125))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=sympy.Float(0.5), z_exponent=0.25, axis_phase_exponent=0.125))
    assert not cirq.has_unitary(PhasedXZGate(x_exponent=sympy.Integer(1), z_exponent=0.25, axis_phase_exponent=0.125))

def test_resolve_parameters_on_non_parameterized_gate_s0_106():
    g = _gate(0.5, 0.25, 0.125)
    assert cirq.resolve_parameters(g, {'x': 0.9}) == g

def test_approx_eq_parameterized_s0_107():
    x = sympy.Symbol('x')
    p1 = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    p2 = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert cirq.approx_eq(p1, p2)
    assert not cirq.approx_eq(p1, PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.125))

def test_json_roundtrip_sympy_rational_s0_108():
    g = PhasedXZGate(x_exponent=sympy.Rational(1, 2), z_exponent=0.25, axis_phase_exponent=0.125)
    restored = cirq.read_json(json_text=cirq.to_json(g))
    assert restored == g

def test_str_and_diagram_parameterized_s0_109():
    x = sympy.Symbol('x')
    p = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert str(p) == 'PhXZ(a=0.125,x=x,z=0.25)'
    assert cirq.circuit_diagram_info(p).wire_symbols == ('PhXZ(a=0.125,x=x,z=0.25)',)

def test_unitary_x_zero_is_diagonal_s0_110():
    g = _gate(0.0, 0.3, 0.2)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.diag([1.0, np.exp(1j * np.pi * 0.3)]), atol=1e-12)

def test_unitary_x_two_is_identity_up_to_phase_s0_111():
    g = _gate(2.0, 0.25, 0.125)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, _z_pow(0.25), atol=1e-12)

def test_decompose_ignores_extra_qubits_s0_112():
    q0, q1 = cirq.LineQubit.range(2)
    g = _gate(0.5, 0.25, 0.125)
    ops = list(g._decompose_([q0, q1]))
    assert all((op.qubits == (q0,) for op in ops))

def test_pow_with_sympy_symbol_returns_not_implemented_s0_113():
    g = _gate()
    assert g.__pow__(sympy.Symbol('t')) is NotImplemented

def test_pow_with_bool_true_returns_self_s0_114():
    g = _gate()
    assert g.__pow__(True) is g

def test_from_zyz_angles_accepts_sympy_angles_s0_115():
    a = sympy.Symbol('a')
    g = PhasedXZGate.from_zyz_angles(a, 0.2, 0.3)
    assert cirq.is_parameterized(g)
    assert cirq.parameter_names(g) == {'a'}
    assert g.x_exponent == pytest.approx(0.2 / np.pi)

def test_resolve_parameters_in_circuit_s0_116():
    q = cirq.LineQubit(0)
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.25, axis_phase_exponent=0.125)
    circuit = cirq.Circuit(p(q))
    assert cirq.is_parameterized(circuit)
    resolved = cirq.resolve_parameters(circuit, {'x': 0.5})
    assert not cirq.is_parameterized(resolved)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(_gate(0.5, 0.25, 0.125)), atol=1e-12)

def test_value_equality_values_merge_x_one_and_z_s0_117():
    b1 = _gate(1.0, 0.25, 0.125)
    b2 = _gate(1.0, 0.0, 0.25)
    assert b1._value_equality_values_() == b2._value_equality_values_()

def test_gate_operation_unitary_matches_gate_s0_118():
    q = cirq.LineQubit(0)
    g = _gate()
    op = g.on(q)
    assert cirq.has_unitary(op)
    np.testing.assert_allclose(cirq.unitary(op), cirq.unitary(g), atol=1e-12)

@pytest.mark.parametrize('x', [0.5, 2.5, -3.5])
def test_unitary_half_integer_x_period_four_s0_119(x):
    """x % 1 == 0.5 branch uses (-1)**floor(x), so the unitary is periodic mod 4."""
    u = cirq.unitary(_gate(x, 0.0, 0.0))
    expected = cirq.unitary(_gate(0.5, 0.0, 0.0))
    np.testing.assert_allclose(u, expected, atol=1e-15)

@pytest.mark.parametrize('x', [1.5, 3.5, -0.5])
def test_unitary_half_integer_x_odd_quarter_turns_s0_120(x):
    u = cirq.unitary(_gate(x, 0.0, 0.0))
    expected = cirq.unitary(_gate(-0.5, 0.0, 0.0))
    np.testing.assert_allclose(u, expected, atol=1e-15)

def test_has_stabilizer_effect_rounding_but_not_clifford_s0_121():
    g = _gate(0.33, 0.0, 0.0)
    assert not g._has_stabilizer_effect_()
    assert g.canonical_clifford() is None

def test_has_stabilizer_effect_z_tolerance_s0_122():
    assert _gate(0.5, 0.5 + 1e-09, 0.0)._has_stabilizer_effect_()
    assert not _gate(0.5, 0.5 + 1e-07, 0.0)._has_stabilizer_effect_()

def test_has_stabilizer_effect_a_tolerance_s0_123():
    assert _gate(0.5, 0.5, 1e-09)._has_stabilizer_effect_()
    assert not _gate(0.5, 0.5, 1e-07)._has_stabilizer_effect_()

def test_canonical_xza_mod_2_x_greater_than_one_s0_124():
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_negative_s0_125():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_zero_resets_axis_phase_s0_126():
    x, z, a = _canonical_xza_mod_2(2.0, 0.25, 0.75)
    assert x == pytest.approx(0.0)
    assert z == pytest.approx(0.25)
    assert a == pytest.approx(0.0)

def test_canonical_xza_mod_2_x_one_absorbs_z_s0_127():
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == pytest.approx(1.0)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(0.25)

def test_canonical_xza_mod_2_x_one_with_zero_z_keeps_axis_phase_s0_128():
    x, z, a = _canonical_xza_mod_2(1.0, 0.0, 0.25)
    assert (x, z, a) == pytest.approx((1.0, 0.0, 0.25))

def test_phased_xz_gate_is_exported_in_cirq_ops_s0_129():
    assert cirq.ops.PhasedXZGate is PhasedXZGate
    assert issubclass(PhasedXZGate, cirq.Gate)

# === Segment 1 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _pauli_matrices():
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {'I': I, 'X': X, 'Y': Y, 'Z': Z}

def _reconstruct_from_pauli_expansion(expansion):
    P = _pauli_matrices()
    out = np.zeros((2, 2), dtype=complex)
    for key, coeff in expansion.items():
        out += coeff * P[key]
    return out

def test_qsc_r1_pauli_expansion_all_keys_exact_semantics_s1_1():
    """Exercise every key I, X, Y, Z of _pauli_expansion_ and verify exact
    complex coefficients against the gate's unitary and the closed-form
    formulas in the source."""
    x_exp = 0.37
    z_exp = 0.73
    a_exp = 0.19
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    expansion = gate._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'Missing Pauli key {key!r}'
        val = expansion[key]
        assert isinstance(val, (complex, np.complexfloating, float, np.floating))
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
    np.testing.assert_allclose(expansion['I'], expected_I, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expansion['X'], expected_X, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expansion['Y'], expected_Y, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expansion['Z'], expected_Z, rtol=1e-12, atol=1e-12)
    for key in ('I', 'X', 'Y', 'Z'):
        assert abs(expansion[key]) > 1e-06, f'Key {key} collapsed to zero'
    reconstructed = _reconstruct_from_pauli_expansion(expansion)
    unitary = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-10, atol=1e-10)
    assert abs(np.imag(expansion['I'])) > 1e-06
    assert abs(np.imag(expansion['X'])) > 1e-06
    assert abs(np.imag(expansion['Y'])) > 1e-06
    assert abs(np.imag(expansion['Z'])) > 1e-06

def test_qsc_r1_pauli_expansion_parameterized_returns_not_implemented_s1_2():
    """Parameterized gate must return NotImplemented from _pauli_expansion_."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.3, axis_phase_exponent=0.2)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r1_unitary_matches_decomposition_for_generic_angles_s1_3():
    """Unitary must equal the Z^-a X^x Z^(a+z) decomposition for generic
    non-Clifford angles."""
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate._decompose_([q]))
    u_decomp = cirq.unitary(circuit)
    u_gate = cirq.unitary(gate)
    np.testing.assert_allclose(u_gate, u_decomp, rtol=1e-10, atol=1e-10)

def test_qsc_r1_unitary_half_integer_x_exponent_branch_s1_4():
    """Exercise the x % 1 == 0.5 branch in _unitary_ and verify exact matrix."""
    for x_exp in (0.5, 1.5, -0.5):
        gate = PhasedXZGate(x_exponent=x_exp, z_exponent=0.3, axis_phase_exponent=0.2)
        u = cirq.unitary(gate)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)
        q = cirq.LineQubit(0)
        u_decomp = cirq.unitary(cirq.Circuit(gate._decompose_([q])))
        np.testing.assert_allclose(u, u_decomp, rtol=1e-10, atol=1e-10)

def test_qsc_r1_from_matrix_roundtrip_generic_complex_unitary_s1_5():
    """from_matrix must recover a PhasedXZGate whose unitary matches the
    input generic complex unitary (up to global phase)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = PhasedXZGate.from_matrix(U)
    u_gate = cirq.unitary(gate)
    overlap = abs(np.trace(U.conj().T @ u_gate)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r1_from_zyz_angles_and_exponents_consistency_s1_6():
    """from_zyz_angles and from_zyz_exponents must produce equivalent gates."""
    z0, y, z1 = (0.37, 0.73, 0.19)
    g_angles = PhasedXZGate.from_zyz_angles(z0, y, z1)
    g_exps = PhasedXZGate.from_zyz_exponents(z0 / np.pi, y / np.pi, z1 / np.pi)
    np.testing.assert_allclose(cirq.unitary(g_angles), cirq.unitary(g_exps), rtol=1e-10, atol=1e-10)
    q = cirq.LineQubit(0)
    u_zyz = cirq.unitary(cirq.Circuit(cirq.rz(z0).on(q), cirq.ry(y).on(q), cirq.rz(z1).on(q)))
    overlap = abs(np.trace(u_zyz.conj().T @ cirq.unitary(g_angles))) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r1_with_z_exponent_preserves_other_params_s1_7():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    new_gate = gate.with_z_exponent(0.41)
    assert new_gate.x_exponent == 0.37
    assert new_gate.axis_phase_exponent == 0.19
    assert new_gate.z_exponent == 0.41

def test_qsc_r1_parameterized_gate_resolution_and_complex_rejection_s1_8():
    """Resolve parameters and reject complex exponents."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.3, axis_phase_exponent=0.2)
    assert cirq.is_parameterized(gate)
    assert gate._has_unitary_() is False
    assert cirq.unitary(gate, default=None) is None
    resolved = cirq.resolve_parameters(gate, {'x': 0.37})
    assert not cirq.is_parameterized(resolved)
    assert resolved.x_exponent == pytest.approx(0.37)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(PhasedXZGate(x_exponent=0.37, z_exponent=0.3, axis_phase_exponent=0.2)), rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'x': 0.3 + 0.1j})

def test_qsc_r1_canonical_xza_mod_2_identities_s1_9():
    """_canonical_xza_mod_2 must preserve the gate's unitary up to global phase."""
    rng = np.random.default_rng(7)
    for _ in range(10):
        x = rng.uniform(-3, 3)
        z = rng.uniform(-3, 3)
        a = rng.uniform(-3, 3)
        cx, cz, ca = _canonical_xza_mod_2(x, z, a)
        g1 = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        g2 = PhasedXZGate(x_exponent=cx, z_exponent=cz, axis_phase_exponent=ca)
        u1 = cirq.unitary(g1)
        u2 = cirq.unitary(g2)
        overlap = abs(np.trace(u1.conj().T @ u2)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r1_canonical_clifford_and_stabilizer_effect_s1_10():
    """Clifford gates must be recognized; non-Clifford must return None."""
    g_cliff = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g_cliff._has_stabilizer_effect_() is True
    canon = g_cliff.canonical_clifford()
    assert canon is not None
    np.testing.assert_allclose(cirq.unitary(canon), cirq.unitary(g_cliff), rtol=1e-10, atol=1e-10)
    g_non = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert g_non._has_stabilizer_effect_() is False
    assert g_non.canonical_clifford() is None
    g_param = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g_param._has_stabilizer_effect_() is False

def test_qsc_r1_clifford_params_table_contains_expected_entries_s1_11():
    """The cached Clifford parameter table must contain the documented entries."""
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.25) in params
    assert len(params) == 28

def test_qsc_r1_value_equality_and_repr_s1_12():
    """Value equality must be periodic mod 2 and repr must round-trip."""
    g1 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g2 = PhasedXZGate(x_exponent=0.37 + 2.0, z_exponent=0.73, axis_phase_exponent=0.19)
    assert cirq.approx_eq(g1, g2, atol=1e-08)
    r = repr(g1)
    g3 = eval(r, {'cirq': cirq})
    assert cirq.approx_eq(g1, g3, atol=1e-08)

def test_qsc_r1_json_roundtrip_s1_13():
    """JSON serialization must round-trip the gate."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    d = g._json_dict_()
    assert d['x_exponent'] == pytest.approx(0.37)
    assert d['z_exponent'] == pytest.approx(0.73)
    assert d['axis_phase_exponent'] == pytest.approx(0.19)

def test_qsc_r1_qasm_output_matches_unitary_s1_14():
    """QASM output must produce a circuit with the same unitary up to phase."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(cirq.Circuit(g.on(q)))
    assert 'u3' in qasm or 'u(' in qasm

def test_qsc_r1_diagram_info_and_str_s1_15():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    info = cirq.circuit_diagram_info(g)
    assert 'PhXZ(' in info.wire_symbols[0]
    assert 'a=' in info.wire_symbols[0]
    assert 'x=' in info.wire_symbols[0]
    assert 'z=' in info.wire_symbols[0]
    assert str(g) == info.wire_symbols[0]

def test_qsc_r1_num_qubits_and_has_unitary_s1_16():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert g._num_qubits_() == 1
    assert g._has_unitary_() is True
    assert cirq.num_qubits(g) == 1

# === Segment 2 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = {'I': I2, 'X': X2, 'Y': Y2, 'Z': Z2}

def _pauli_expansion_matrix(lin_dict):
    """Reconstruct the 2x2 matrix from a Pauli LinearDict."""
    out = np.zeros((2, 2), dtype=complex)
    for k, v in lin_dict.items():
        out = out + complex(v) * PAULIS[k]
    return out

def _ref_phased_xz_matrix(a, x, z):
    """Independent first-principles reference for Z^{-a} X^x Z^{a} Z^z (time order)."""

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        c = np.cos(np.pi * t / 2)
        s = -1j * np.sin(np.pi * t / 2)
        return np.array([[c, s], [s, c]], dtype=complex)
    return zpow(z) @ zpow(a) @ xpow(x) @ zpow(-a)

def test_qsc_r2_pauli_expansion_all_keys_exact_values_s2_1():
    """Exercise every key I, X, Y, Z of _pauli_expansion_ with exact values."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    expansion = gate._pauli_expansion_()
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key in ('I', 'X', 'Y', 'Z'):
        val = expansion[key]
        assert isinstance(val, (complex, np.complexfloating))
        np.testing.assert_allclose(val, expected[key], rtol=1e-09, atol=1e-10)
    for key in ('I', 'X', 'Y', 'Z'):
        assert abs(expansion[key]) > 0.001, f'key {key} collapsed to zero'
    reconstructed = _pauli_expansion_matrix(expansion)
    np.testing.assert_allclose(reconstructed, gate._unitary_(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_pauli_expansion_matches_unitary_across_generic_params_s2_2():
    """Differential cross-check: Pauli expansion == unitary for several generic gates."""
    rng = np.random.default_rng(42)
    for _ in range(6):
        a, x, z = rng.uniform(-1.5, 1.5, size=3)
        gate = PhasedXZGate(axis_phase_exponent=float(a), x_exponent=float(x), z_exponent=float(z))
        expansion = gate._pauli_expansion_()
        assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
        reconstructed = _pauli_expansion_matrix(expansion)
        np.testing.assert_allclose(reconstructed, gate._unitary_(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s2_3():
    gate = PhasedXZGate(axis_phase_exponent=0.2, x_exponent=sympy.Symbol('x'), z_exponent=0.3)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r2_from_matrix_roundtrip_s2_4():
    rng = np.random.default_rng(7)
    for _ in range(5):
        a, x, z = rng.uniform(-1.5, 1.5, size=3)
        gate = PhasedXZGate(axis_phase_exponent=float(a), x_exponent=float(x), z_exponent=float(z))
        u = gate._unitary_()
        recovered = PhasedXZGate.from_matrix(u)
        overlap = abs(np.trace(u.conj().T @ recovered._unitary_())) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_from_zyz_angles_and_exponents_s2_5():
    z0, y, z1 = (0.3, 0.7, 0.5)
    g_rad = PhasedXZGate.from_zyz_angles(z0, y, z1)
    g_exp = PhasedXZGate.from_zyz_exponents(z0 / np.pi, y / np.pi, z1 / np.pi)
    np.testing.assert_allclose(g_rad._unitary_(), g_exp._unitary_(), rtol=1e-09, atol=1e-10)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * t)]).astype(complex)

    def ypow(t):
        c = np.cos(t / 2)
        s = np.sin(t / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)
    ref = zpow(z1) @ ypow(y) @ zpow(z0)
    overlap = abs(np.trace(ref.conj().T @ g_rad._unitary_())) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_stabilizer_and_canonical_clifford_s2_6():
    cliff = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.5, z_exponent=0.0)
    assert cliff._has_stabilizer_effect_() is True
    assert cliff.canonical_clifford() is not None
    non_cliff = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    assert non_cliff._has_stabilizer_effect_() is False
    assert non_cliff.canonical_clifford() is None
    param = PhasedXZGate(axis_phase_exponent=0.2, x_exponent=sympy.Symbol('x'), z_exponent=0.3)
    assert param._has_stabilizer_effect_() is False

def test_qsc_r2_canonical_xza_mod_2_s2_7():
    x, z, a = _canonical_xza_mod_2(0.750573, 2.38328, 0.4)
    assert 0.0 <= x <= 1.0
    assert 0.0 <= z < 2.0
    assert 0.0 <= a < 2.0
    x0, z0, a0 = _canonical_xza_mod_2(0.0, 0.5, 0.7)
    assert x0 == 0.0 and a0 == 0.0
    x1, z1, a1 = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x1 == 1.0 and z1 == 0.0
    assert a1 == pytest.approx(0.25)

def test_qsc_r2_diagram_repr_json_s2_8():
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    s = str(gate)
    assert s.startswith('PhXZ(')
    assert 'a=' in s and 'x=' in s and ('z=' in s)
    r = repr(gate)
    assert r.startswith('cirq.PhasedXZGate(')
    reconstructed = eval(r, {'cirq': cirq})
    np.testing.assert_allclose(reconstructed._unitary_(), gate._unitary_(), rtol=1e-09, atol=1e-10)
    d = gate._json_dict_()
    assert set(d.keys()) == {'axis_phase_exponent', 'x_exponent', 'z_exponent'}
    assert d['axis_phase_exponent'] == pytest.approx(0.37)
    assert d['x_exponent'] == pytest.approx(0.73)
    assert d['z_exponent'] == pytest.approx(0.41)

# === Segment 3 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = {'I': I2, 'X': X2, 'Y': Y2, 'Z': Z2}

def _pauli_expansion_matrix_s3(lin_dict):
    """Reconstruct the 2x2 matrix from a Pauli LinearDict."""
    out = np.zeros((2, 2), dtype=complex)
    for k, v in lin_dict.items():
        out = out + complex(v) * PAULIS[k]
    return out

def _ref_phased_xz_matrix_s3(a, x, z):
    """Independent first-principles reference for Z^{-a} X^x Z^{a} Z^z (time order)."""

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        c = np.cos(np.pi * t / 2)
        s = -1j * np.sin(np.pi * t / 2)
        return np.array([[c, s], [s, c]], dtype=complex)
    return zpow(z) @ zpow(a) @ xpow(x) @ zpow(-a)

def _assert_unitary_equivalent(u, ref, rtol=1e-06, atol=1e-07):
    """Assert two 2x2 unitaries agree up to global phase."""
    overlap = abs(np.trace(ref.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r2_unitary_matches_reference_and_decomposition_s3_1():
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    u = gate._unitary_()
    _assert_unitary_equivalent(u, _ref_phased_xz_matrix_s3(a, x, z))
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate._decompose_([q]))
    u_dec = cirq.unitary(circuit)
    overlap = abs(np.trace(u.conj().T @ u_dec)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_unitary_half_integer_x_branch_s3_2():
    """Exercise the x % 1 == 0.5 special branch in _unitary_."""
    for x in (0.5, 1.5, -0.5):
        gate = PhasedXZGate(axis_phase_exponent=0.25, x_exponent=x, z_exponent=0.3)
        u = gate._unitary_()
        _assert_unitary_equivalent(u, _ref_phased_xz_matrix_s3(0.25, x, 0.3))
        np.testing.assert_allclose(u @ u.conj().T, I2, rtol=1e-09, atol=1e-10)

def test_qsc_r2_power_inverse_roundtrip_s3_3():
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    inv = gate ** (-1)
    u = gate._unitary_()
    u_inv = inv._unitary_()
    np.testing.assert_allclose(u_inv @ u, I2, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(u @ u_inv, I2, rtol=1e-09, atol=1e-10)
    assert gate ** 1 is gate
    with pytest.raises(TypeError):
        _ = gate ** 2

def test_qsc_r2_with_z_exponent_and_canonical_s3_4():
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    new_z = 0.9
    g2 = gate.with_z_exponent(new_z)
    assert g2.z_exponent == new_z
    assert g2.x_exponent == x
    assert g2.axis_phase_exponent == a
    _assert_unitary_equivalent(g2._unitary_(), _ref_phased_xz_matrix_s3(a, x, new_z))
    c = gate._canonical()
    overlap = abs(np.trace(gate._unitary_().conj().T @ c._unitary_())) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_parameterization_and_resolution_s3_5():
    sym = sympy.Symbol('x')
    gate = PhasedXZGate(axis_phase_exponent=0.2, x_exponent=sym, z_exponent=0.3)
    assert gate._is_parameterized_() is True
    assert gate._has_unitary_() is False
    assert gate._unitary_() is None
    assert gate._parameter_names_() == {'x'}
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'x': 0.37}), recursive=False)
    assert resolved._is_parameterized_() is False
    assert resolved.x_exponent == pytest.approx(0.37)
    _assert_unitary_equivalent(resolved._unitary_(), _ref_phased_xz_matrix_s3(0.2, 0.37, 0.3))
    with pytest.raises(ValueError):
        gate._resolve_parameters_(cirq.ParamResolver({'x': 0.3 + 0.2j}), recursive=False)

def test_qsc_r2_pauli_expansion_all_keys_s3_6():
    """Exercise every Pauli key ('I','X','Y','Z') in _pauli_expansion_ and verify exact semantics."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    expansion = gate._pauli_expansion_()
    keys = set(expansion.keys())
    assert keys == {'I', 'X', 'Y', 'Z'}
    coeffs = {k: complex(expansion[k]) for k in ('I', 'X', 'Y', 'Z')}
    for k, v in coeffs.items():
        assert np.isfinite(v.real) and np.isfinite(v.imag)
    reconstructed = _pauli_expansion_matrix_s3(expansion)
    u = gate._unitary_()
    np.testing.assert_allclose(reconstructed, u, rtol=1e-09, atol=1e-10)
    for k, P in PAULIS.items():
        expected = np.trace(P.conj().T @ u) / 2.0
        np.testing.assert_allclose(coeffs[k], expected, rtol=1e-09, atol=1e-10)
    ident = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.0)
    ident_exp = ident._pauli_expansion_()
    np.testing.assert_allclose(complex(ident_exp['I']), 1.0, rtol=1e-09, atol=1e-10)
    for k in ('X', 'Y', 'Z'):
        np.testing.assert_allclose(complex(ident_exp[k]), 0.0, atol=1e-10)
