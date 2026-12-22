# === Segment 0 ===
"""Comprehensive tests for cirq.ops.phased_x_z_gate."""
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def expected_unitary(x, z, a):
    c = math.cos(math.pi * x / 2)
    s = math.sin(math.pi * x / 2)
    return np.array([[np.exp(1j * np.pi * x / 2) * c, -1j * np.exp(1j * np.pi * (x / 2 - a)) * s], [-1j * np.exp(1j * np.pi * (x / 2 + z + a)) * s, np.exp(1j * np.pi * (x / 2 + z)) * c]])

def test_constructor_and_properties_s0_1():
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=-0.125)
    assert g.x_exponent == 0.25
    assert g.z_exponent == 0.5
    assert g.axis_phase_exponent == -0.125
    assert g.num_qubits() == 1
    assert isinstance(g, cirq.Gate)

def test_constructor_keyword_only_s0_2():
    with pytest.raises(TypeError):
        PhasedXZGate(0.25, 0.5, 0.0)

def test_from_zyz_exponents_s0_3():
    g = PhasedXZGate.from_zyz_exponents(z0=0.2, y=0.3, z1=0.4)
    assert isinstance(g, PhasedXZGate)
    assert g.x_exponent == 0.3
    assert g.axis_phase_exponent == pytest.approx(-0.2 + 0.5)
    assert g.z_exponent == pytest.approx(0.2 + 0.4)

def test_from_zyz_angles_s0_4():
    z0, y, z1 = (0.3, 0.7, -0.2)
    g = PhasedXZGate.from_zyz_angles(z0, y, z1)
    assert g.x_exponent == pytest.approx(y / np.pi)
    assert g.z_exponent == pytest.approx((z0 + z1) / np.pi)
    assert g.axis_phase_exponent == pytest.approx(-z0 / np.pi + 0.5)

@pytest.mark.parametrize('z0,y,z1', [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (np.pi / 2, np.pi, -np.pi / 3), (-0.7, 0.4, 1.2)])
def test_from_zyz_angles_unitary_equivalence_s0_5(z0, y, z1):
    g = PhasedXZGate.from_zyz_angles(z0, y, z1)
    q = cirq.LineQubit(0)
    expected = cirq.unitary(cirq.Circuit(cirq.rz(z0).on(q), cirq.ry(y).on(q), cirq.rz(z1).on(q))).reshape(2, 2)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), expected)

@pytest.mark.parametrize('z0,y,z1', [(0.0, 0.0, 0.0), (0.2, 0.3, 0.4), (-0.5, 1.0, 0.25), (1.3, -0.8, 0.9)])
def test_from_zyz_exponents_unitary_equivalence_s0_6(z0, y, z1):
    g = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    q = cirq.LineQubit(0)
    expected = cirq.unitary(cirq.Circuit(cirq.ZPowGate(exponent=z0).on(q), cirq.YPowGate(exponent=y).on(q), cirq.ZPowGate(exponent=z1).on(q))).reshape(2, 2)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), expected)

@pytest.mark.parametrize('x,z,a', [(0.0, 0.0, 0.0), (0.25, 0.5, 0.125), (0.5, 0.0, 0.0), (1.0, 0.0, 0.25), (0.7, -1.2, 0.3), (-0.5, 0.2, 0.1), (1.5, 0.2, 0.1), (0.0, 0.5, 0.3), (2.0, 0.3, 0.4), (3.2, 4.5, -2.2)])
def test_unitary_matches_formula_s0_7(x, z, a):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    np.testing.assert_allclose(cirq.unitary(g), expected_unitary(x, z, a), atol=1e-12)

@pytest.mark.parametrize('x', [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5])
def test_unitary_exact_at_half_integer_x_s0_8(x):
    g = PhasedXZGate(x_exponent=x, z_exponent=0.2, axis_phase_exponent=0.1)
    u = g._unitary_()
    assert u[0, 0].real == 0.5
    assert u[0, 0].imag == 0.5 * (-1) ** math.floor(x)
    np.testing.assert_allclose(u, expected_unitary(x, 0.2, 0.1), atol=1e-12)

def test_unitary_is_unitary_s0_9():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=-0.81, axis_phase_exponent=0.23)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    assert abs(np.linalg.det(u)) == pytest.approx(1.0, abs=1e-12)

def test_has_unitary_and_parameterized_s0_10():
    g = PhasedXZGate(x_exponent=0.2, z_exponent=0.3, axis_phase_exponent=0.4)
    assert cirq.has_unitary(g)
    assert g._has_unitary_()
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.3, axis_phase_exponent=0.4)
    assert cirq.is_parameterized(p)
    assert not cirq.has_unitary(p)
    assert p._has_unitary_() is False
    assert p._unitary_() is None

def test_canonical_x_in_range_s0_11():
    for x in [-5.3, -1.2, -0.1, 0.0, 0.3, 1.0, 1.7, 2.0, 4.9, 10.1]:
        c = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)._canonical()
        assert isinstance(c, PhasedXZGate)
        assert 0.0 <= c.x_exponent <= 1.0

def test_canonical_z_and_a_range_s0_12():
    for z in [-5.3, -1.2, -0.1, 0.0, 0.3, 1.0, 1.7, 2.0, 4.9]:
        c = PhasedXZGate(x_exponent=0.3, z_exponent=z, axis_phase_exponent=0.2)._canonical()
        assert -1.0 < c.z_exponent <= 1.0
    for a in [-5.3, -1.2, -0.1, 0.0, 0.3, 1.0, 1.7, 2.0, 4.9]:
        c = PhasedXZGate(x_exponent=0.3, z_exponent=0.1, axis_phase_exponent=a)._canonical()
        assert -1.0 < c.axis_phase_exponent <= 1.0

def test_canonical_zero_x_makes_axis_phase_zero_s0_13():
    c = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)._canonical()
    assert c.x_exponent == 0
    assert c.axis_phase_exponent == 0
    assert c.z_exponent == pytest.approx(0.3)
    c2 = PhasedXZGate(x_exponent=4.0, z_exponent=0.3, axis_phase_exponent=0.7)._canonical()
    assert c2.x_exponent == 0
    assert c2.axis_phase_exponent == 0

def test_canonical_180_degree_x_absorbs_z_s0_14():
    c = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.2)._canonical()
    assert c.x_exponent == 1
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == pytest.approx(0.4)

def test_canonical_positive_x_greater_than_one_s0_15():
    c = PhasedXZGate(x_exponent=1.7, z_exponent=0.0, axis_phase_exponent=0.2)._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.axis_phase_exponent == pytest.approx(-0.8)

def test_canonical_negative_x_flips_axis_phase_s0_16():
    c = PhasedXZGate(x_exponent=-0.3, z_exponent=0.0, axis_phase_exponent=0.2)._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.axis_phase_exponent == pytest.approx(-0.8)

@pytest.mark.parametrize('x,z,a', [(0.3, 0.2, 0.1), (-0.3, 0.2, 0.1), (1.7, 0.2, 0.1), (1.0, 0.4, 0.2), (0.0, 0.4, 0.2), (3.5, 3.0, 5.3), (-4.1, -2.7, 8.9), (1.0, 0.0, 0.3)])
def test_canonical_preserves_unitary_up_to_global_phase_s0_17(x, z, a):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    c = g._canonical()
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(c))

def test_canonical_symbolic_x_unchanged_s0_18():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.x_exponent == s
    assert c.z_exponent == 0.5
    assert c.axis_phase_exponent == 0.2
    assert c.z_exponent == 0.5

def test_canonical_symbolic_z_unchanged_s0_19():
    s = sympy.Symbol('z')
    g = PhasedXZGate(x_exponent=0.3, z_exponent=s, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.z_exponent == s
    assert c.x_exponent == 0.3
    assert c.axis_phase_exponent == 0.2

def test_canonical_symbolic_a_unchanged_s0_20():
    s = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.1, axis_phase_exponent=s)
    c = g._canonical()
    assert c.axis_phase_exponent == s

def test_canonical_x_equals_one_with_symbolic_z_s0_21():
    s = sympy.Symbol('z')
    g = PhasedXZGate(x_exponent=1.0, z_exponent=s, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.x_exponent == 1
    assert c.z_exponent == 0.0
    assert sympy.simplify(c.axis_phase_exponent - (s / 2 + 0.2)) == 0

def test_value_equality_canonical_equivalence_s0_22():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    g2 = PhasedXZGate(x_exponent=1.5, z_exponent=2.25, axis_phase_exponent=1.125)
    assert g1 == g2
    assert cirq.approx_eq(g1, g2)
    assert hash(g1) == hash(g2)

def test_value_equality_symbolic_s0_23():
    s = sympy.Symbol('x')
    p1 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.1)
    p2 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.1)
    p3 = PhasedXZGate(x_exponent=sympy.Symbol('y'), z_exponent=0.5, axis_phase_exponent=0.1)
    assert p1 == p2
    assert p1 != p3
    assert p1._value_equality_values_() == (s, 0.5, 0.1)

def test_value_equality_approximate_s0_24():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    g2 = PhasedXZGate(x_exponent=0.5 + 1e-09, z_exponent=0.25, axis_phase_exponent=0.125)
    assert g1 != g2
    assert cirq.approx_eq(g1, g2, atol=1e-08)

def test_not_equal_to_other_types_s0_25():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g != cirq.XPowGate(exponent=0.5)
    assert g != 'PhasedXZGate'

@pytest.mark.parametrize('mat', [cirq.unitary(cirq.I), cirq.unitary(cirq.X), cirq.unitary(cirq.Y), cirq.unitary(cirq.Z), cirq.unitary(cirq.H), cirq.unitary(cirq.S), cirq.unitary(cirq.T), cirq.unitary(cirq.XPowGate(exponent=0.3)), cirq.testing.random_unitary(2, random_state=42), cirq.testing.random_unitary(2, random_state=7)])
def test_from_matrix_round_trip_s0_26(mat):
    g = PhasedXZGate.from_matrix(mat)
    assert isinstance(g, PhasedXZGate)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), mat)
    assert g == g._canonical()
    assert 0.0 <= g.x_exponent <= 1.0
    assert -1.0 < g.z_exponent <= 1.0
    assert -1.0 < g.axis_phase_exponent <= 1.0

def test_from_matrix_known_gates_s0_27():
    assert PhasedXZGate.from_matrix(cirq.unitary(cirq.X)) == PhasedXZGate(x_exponent=1, z_exponent=0, axis_phase_exponent=0)
    assert PhasedXZGate.from_matrix(cirq.unitary(cirq.Z)) == PhasedXZGate(x_exponent=0, z_exponent=1, axis_phase_exponent=0)

def test_with_z_exponent_s0_28():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    g2 = g.with_z_exponent(0.75)
    assert isinstance(g2, PhasedXZGate)
    assert g2.x_exponent == 0.3
    assert g2.z_exponent == 0.75
    assert g2.axis_phase_exponent == 0.1
    assert g.z_exponent == 0.2
    s = sympy.Symbol('z')
    assert g.with_z_exponent(s).z_exponent == s

def test_qasm_s0_29():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    qasm = cirq.qasm(cirq.Circuit(g.on(q)))
    assert 'u3(' in qasm
    from cirq.circuits import qasm_output
    ugate = qasm_output.QasmUGate(lmda=0.5 - 0.1, theta=0.3, phi=0.2 + 0.1 - 0.5)
    expected = cirq.qasm(cirq.Circuit(ugate.on(q)))
    assert qasm.splitlines()[-1] == expected.splitlines()[-1]

def test_decompose_s0_30():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    ops_ = list(g._decompose_([q]))
    assert ops_ == [cirq.Z(q) ** (-0.1), cirq.X(q) ** 0.3, cirq.Z(q) ** (0.1 + 0.2)]
    assert cirq.decompose_once(g.on(q)) == ops_
    circuit = cirq.Circuit(cirq.decompose(g.on(q)))
    np.testing.assert_allclose(cirq.unitary(circuit).reshape(2, 2), cirq.unitary(g), atol=1e-12)

def test_decompose_skips_index_check_s0_31():
    q0, q1 = cirq.LineQubit.range(2)
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=-0.1)
    ops_ = list(g._decompose_([q0, q1]))
    assert all((op.qubits == (q0,) for op in ops_))

def test_pow_one_returns_self_s0_32():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert g ** 1 is g
    assert cirq.pow(g, 1) is g

def test_pow_negative_one_s0_33():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    inv = g ** (-1)
    assert isinstance(inv, PhasedXZGate)
    assert inv.x_exponent == -0.3
    assert inv.z_exponent == -0.2
    assert inv.axis_phase_exponent == pytest.approx(0.3)
    np.testing.assert_allclose(cirq.unitary(inv), cirq.unitary(g).conj().T, atol=1e-12)
    assert cirq.approx_eq(cirq.inverse(g), inv)

def test_pow_other_exponents_not_implemented_s0_34():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert g.__pow__(2) is NotImplemented
    assert g.__pow__(0.5) is NotImplemented
    with pytest.raises(TypeError):
        _ = g ** 2

def test_parameterization_protocols_s0_35():
    s = sympy.Symbol('x')
    assert not cirq.is_parameterized(PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=s, z_exponent=0.2, axis_phase_exponent=0.1))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=0.3, z_exponent=s, axis_phase_exponent=0.1))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=s))
    p = PhasedXZGate(x_exponent=s, z_exponent=0.2, axis_phase_exponent=0.1)
    assert p._is_parameterized_() is True
    assert p._parameter_names_() == {'x'}
    assert cirq.parameter_names(p) == {'x'}
    p2 = PhasedXZGate(x_exponent=s + sympy.Symbol('y'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=0)
    assert cirq.parameter_names(p2) == {'x', 'y', 'z'}

def test_resolve_parameters_basic_s0_36():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=s('a'))
    r = cirq.resolve_parameters(p, {'x': 0.5, 'z': 0.25, 'a': 0.125})
    assert isinstance(r, PhasedXZGate)
    assert r.x_exponent == 0.5
    assert r.z_exponent == 0.25
    assert r.axis_phase_exponent == 0.125
    assert not cirq.is_parameterized(r)

def test_resolve_parameters_real_integer_types_converted_to_float_s0_37():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=s('a'))
    r = cirq.resolve_parameters(p, {'x': 1, 'z': np.int64(2), 'a': np.float32(0.5)})
    assert isinstance(r.x_exponent, float)
    assert isinstance(r.z_exponent, float)
    assert isinstance(r.axis_phase_exponent, float)
    assert r.x_exponent == 1.0
    assert r.z_exponent == 2.0
    assert r.axis_phase_exponent == pytest.approx(0.5)

def test_resolve_parameters_partial_leaves_symbolic_s0_38():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=0.1)
    r = cirq.resolve_parameters(p, {'x': 0.5})
    assert r.x_exponent == 0.5
    assert r.z_exponent == s('z')
    assert cirq.is_parameterized(r)

def test_resolve_parameters_recursive_s0_39():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=0.1)
    r_rec = cirq.resolve_parameters(p, {'x': 'y', 'y': 0.5}, recursive=True)
    assert r_rec.x_exponent == 0.5
    r_nonrec = cirq.resolve_parameters(p, {'x': 'y', 'y': 0.5}, recursive=False)
    assert r_nonrec.x_exponent == s('y')

def test_resolve_parameters_complex_raises_s0_40():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=s('a'))
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(p, {'x': 1j})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(p, {'z': 1 + 2j})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(p, {'a': 2j})

def test_resolve_parameters_multiple_complex_values_s0_41():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=0, axis_phase_exponent=0)
    with pytest.raises(ValueError, match='Complex exponent \\(1\\+2j\\) not allowed'):
        cirq.resolve_parameters(p, {'x': 1 + 2j})

def test_phase_by_s0_42():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    pb = cirq.phase_by(g, 0.2, 0)
    assert isinstance(pb, PhasedXZGate)
    assert pb.x_exponent == 0.3
    assert pb.z_exponent == 0.2
    assert pb.axis_phase_exponent == pytest.approx(0.1 + 0.4)
    z = cirq.unitary(cirq.Z ** 0.4)
    np.testing.assert_allclose(cirq.unitary(pb), z @ cirq.unitary(g) @ z.conj().T, atol=1e-12)

def test_phase_by_wrong_qubit_index_raises_s0_43():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    with pytest.raises(AssertionError):
        cirq.phase_by(g, 0.2, 1)

def test_pauli_expansion_s0_44():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    exp = cirq.pauli_expansion(g)
    assert set(exp.keys()) == {'I', 'X', 'Y', 'Z'}
    paulis = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.array([[1, 0], [0, -1]])}
    reconstructed = sum((exp[k] * paulis[k] for k in exp))
    np.testing.assert_allclose(reconstructed, cirq.unitary(g), atol=1e-12)

def test_pauli_expansion_of_identity_like_gate_s0_45():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    exp = cirq.pauli_expansion(g)
    assert exp['I'] == pytest.approx(1.0)
    assert exp['X'] == pytest.approx(0.0, abs=1e-12)
    assert exp['Y'] == pytest.approx(0.0, abs=1e-12)
    assert exp['Z'] == pytest.approx(0.0, abs=1e-12)

def test_pauli_expansion_parameterized_returns_not_implemented_s0_46():
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert p._pauli_expansion_() is NotImplemented
    with pytest.raises(TypeError):
        cirq.pauli_expansion(p)

def test_circuit_diagram_info_and_str_s0_47():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols == ('PhXZ(a=0.1,x=0.3,z=0.2)',)
    assert str(g) == 'PhXZ(a=0.1,x=0.3,z=0.2)'
    q = cirq.LineQubit(0)
    cirq.testing.assert_has_diagram(cirq.Circuit(g.on(q)), '0: ───PhXZ(a=0.1,x=0.3,z=0.2)───')

def test_repr_and_eval_round_trip_s0_48():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert repr(g) == 'cirq.PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.3, z_exponent=0.2)'
    assert cirq.approx_eq(eval(repr(g), {'cirq': cirq}), g)
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.1)
    assert "x_exponent=sympy.Symbol('x')" in repr(p)
    assert cirq.approx_eq(eval(repr(p), {'cirq': cirq, 'sympy': sympy}), p)

def test_json_round_trip_s0_49():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    json_text = cirq.to_json(g)
    restored = cirq.read_json(json_text=json_text)
    assert isinstance(restored, PhasedXZGate)
    assert restored == g
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.1)
    restored_p = cirq.read_json(json_text=cirq.to_json(p))
    assert restored_p == p

def test_json_dict_contents_s0_50():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    d = g._json_dict_()
    assert d == {'axis_phase_exponent': 0.1, 'x_exponent': 0.3, 'z_exponent': 0.2}

@pytest.mark.parametrize('x,z,a,expected', [(0.0, 0.0, 0.0, True), (0.5, 0.0, 0.0, True), (0.5, 0.0, 0.5, True), (0.5, 0.5, 0.0, True), (1.0, 0.0, 0.25, True), (1.0, 0.0, 0.5, True), (0.0, 0.5, 0.0, True), (0.0, 1.0, 0.0, True), (0.5, 0.5, 0.5, True), (1.0, 0.0, 0.75, True), (0.0, 0.0, 0.5, True), (1.0, 0.5, 0.2, False), (0.25, 0.0, 0.0, False), (0.5, 0.25, 0.0, False), (0.3, 0.2, 0.1, False), (0.5, 0.0, 0.25, False), (1.0, 0.0, 0.2, False)])
def test_has_stabilizer_effect_s0_51(x, z, a, expected):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.has_stabilizer_effect(g) is expected
    assert g._has_stabilizer_effect_() is expected

def test_has_stabilizer_effect_parameterized_false_s0_52():
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not p._has_stabilizer_effect_()
    assert not cirq.has_stabilizer_effect(p)

def test_has_stabilizer_effect_within_tolerance_s0_53():
    g = PhasedXZGate(x_exponent=0.5 + 1e-09, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    assert cirq.has_stabilizer_effect(g)
    g_far = PhasedXZGate(x_exponent=0.5 + 0.0001, z_exponent=0.5, axis_phase_exponent=0.0)
    assert not g_far._has_stabilizer_effect_()

def test_has_stabilizer_effect_modulo_2_s0_54():
    g = PhasedXZGate(x_exponent=2.5, z_exponent=2.0, axis_phase_exponent=2.0)
    assert g._has_stabilizer_effect_()
    g2 = PhasedXZGate(x_exponent=-1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g2._has_stabilizer_effect_()

def test_canonical_clifford_returns_none_for_non_clifford_s0_55():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert g.canonical_clifford() is None

def test_canonical_clifford_returns_self_if_already_canonical_s0_56():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    assert g.canonical_clifford() is g

def test_canonical_clifford_canonicalizes_noncanonical_clifford_s0_57():
    g = PhasedXZGate(x_exponent=2.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    c = g.canonical_clifford()
    assert c is not g
    assert isinstance(c, PhasedXZGate)
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == (0.0, 0.0, 0.0)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(c))

def test_canonical_clifford_rounds_within_tolerance_s0_58():
    g = PhasedXZGate(x_exponent=0.5 + 1e-09, z_exponent=0.5, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == (0.5, 0.5, 0.0)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(c))

def test_canonical_xza_mod_2_helper_s0_59():
    assert _canonical_xza_mod_2(0.3, 0.2, 0.1) == (0.3, 0.2, pytest.approx(0.1))
    x, z, a = _canonical_xza_mod_2(-0.3, 0.2, 0.1)
    assert x == pytest.approx(0.3)
    assert z == pytest.approx(0.2)
    assert a == pytest.approx(1.1)
    x, z, a = _canonical_xza_mod_2(0.0, 0.3, 0.7)
    assert (x, a) == (0.0, 0.0)
    assert z == pytest.approx(0.3)
    x, z, a = _canonical_xza_mod_2(1.0, 0.4, 0.2)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.4)

def test_canonical_xza_mod_2_consistent_with_canonical_s0_60():
    for x in [-3.4, -0.7, 0.0, 0.25, 1.0, 1.6, 2.3]:
        for z in [-2.5, -0.3, 0.0, 0.5, 1.2, 3.1]:
            for a in [-1.7, 0.0, 0.33, 1.0, 2.8]:
                g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
                c = g._canonical()
                cx, cz, ca = _canonical_xza_mod_2(x, z, a)
                assert cx == pytest.approx(c.x_exponent)
                assert cz == pytest.approx(c.z_exponent % 2)
                assert ca == pytest.approx(c.axis_phase_exponent % 2)

def test_clifford_params_cache_and_contents_s0_61():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.25) in params
    assert (0.3, 0.2, 0.1) not in params
    assert _clifford_as_phasedzx_params() is params

def test_circuit_with_parameterized_gate_s0_62():
    q = cirq.LineQubit(0)
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    circuit = cirq.Circuit(p.on(q))
    assert cirq.is_parameterized(circuit)
    resolved = cirq.resolve_parameters(circuit, {'x': 0.5})
    np.testing.assert_allclose(cirq.unitary(resolved).reshape(2, 2), cirq.unitary(cirq.X ** 0.5), atol=1e-12)

def test_global_phase_equivalence_for_equivalent_params_s0_63():
    g1 = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=2.3, z_exponent=2.2, axis_phase_exponent=2.1)
    np.testing.assert_allclose(cirq.unitary(g1), cirq.unitary(g2), atol=1e-12)

def test_gate_is_diagrammable_in_circuit_s0_64():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    circuit = cirq.Circuit(g.on(q))
    assert circuit == cirq.Circuit(g.on(q))
    assert len(circuit) == 1

def test_qasm_selection_branch_direct_call_s0_65():
    from cirq.circuits import qasm_output
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    out = PhasedXZGate._qasm_(g, args, (q,))
    ugate = qasm_output.QasmUGate(lmda=0.5 - 0.1, theta=0.3, phi=0.2 + 0.1 - 0.5)
    expected = ugate._qasm_((q,), args)
    assert out == expected

def test_from_matrix_ignores_global_phase_s0_66():
    u = cirq.unitary(cirq.XPowGate(exponent=0.3))
    g1 = PhasedXZGate.from_matrix(u)
    g2 = PhasedXZGate.from_matrix(1j * u)
    assert g1 == g2

def test_num_qubits_protocol_s0_67():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert cirq.num_qubits(g) == 1
    assert g.num_qubits() == 1

def test_gate_on_requires_single_qubit_s0_68():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        _ = g.on(q0, q1)

def test_canonical_of_integers_keeps_integer_types_s0_69():
    c = PhasedXZGate(x_exponent=0, z_exponent=1, axis_phase_exponent=0)._canonical()
    assert c.x_exponent == 0
    assert c.z_exponent == 1
    assert c.axis_phase_exponent == 0
    assert isinstance(c.x_exponent, int)
    assert isinstance(c.z_exponent, int)
    assert isinstance(c.axis_phase_exponent, int)

def test_value_equality_values_are_periodic_values_s0_70():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    vals = g._value_equality_values_()
    assert len(vals) == 3
    assert all((isinstance(v, cirq.PeriodicValue) for v in vals))
    assert vals[0].value == pytest.approx(0.3)
    assert vals[0].period == 2
    assert vals[1].period == 2
    assert vals[2].period == 2

def test_equality_is_periodic_in_exponents_s0_71():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert cirq.approx_eq(g, PhasedXZGate(x_exponent=0.3 + 2, z_exponent=0.2, axis_phase_exponent=0.1))
    assert cirq.approx_eq(g, PhasedXZGate(x_exponent=0.3, z_exponent=0.2 - 2, axis_phase_exponent=0.1))
    assert cirq.approx_eq(g, PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1 + 2))
    assert g == PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)

def test_equal_gates_have_same_unitary_s0_72():
    g1 = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=0.3 + 4, z_exponent=0.2 - 2, axis_phase_exponent=0.1 + 6)
    assert cirq.approx_eq(g1, g2)
    np.testing.assert_allclose(cirq.unitary(g1), cirq.unitary(g2), atol=1e-09)

@pytest.mark.parametrize('x,z,a', [(0.5, 0.0, 0.0), (0.5, 0.0, 0.5), (0.5, 0.0, 1.0), (0.5, 0.5, 0.0), (1.0, 0.0, 0.25), (1.0, 0.0, 0.5), (1.0, 0.0, 0.75)])
def test_clifford_gates_match_clifford_tableau_s0_73(x, z, a):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.has_stabilizer_effect(g)
    for pauli in [cirq.X, cirq.Y, cirq.Z]:
        u = cirq.unitary(g)
        conj = u @ cirq.unitary(pauli) @ u.conj().T
        matches = [np.isclose(conj, s * cirq.unitary(p)).all() for p in [cirq.X, cirq.Y, cirq.Z] for s in [1, -1]]
        assert any(matches)

def test_from_matrix_canonical_for_identity_s0_74():
    g = PhasedXZGate.from_matrix(np.eye(2))
    assert g.x_exponent == pytest.approx(0.0, abs=1e-12)
    assert g.z_exponent == pytest.approx(0.0, abs=1e-12)
    assert g.axis_phase_exponent == pytest.approx(0.0, abs=1e-12)

@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_from_matrix_random_round_trip_s0_75(seed):
    u = cirq.testing.random_unitary(2, random_state=seed)
    g = PhasedXZGate.from_matrix(u)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), u)
    assert cirq.approx_eq(PhasedXZGate.from_matrix(cirq.unitary(g)), g, atol=1e-07)

def test_with_z_exponent_preserves_type_and_canonicity_s0_76():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    g2 = g.with_z_exponent(0.2)
    assert g2 == g
    assert g2 is not g

def test_decompose_parameterized_gate_s0_77():
    q = cirq.LineQubit(0)
    x = sympy.Symbol('x')
    p = PhasedXZGate(x_exponent=x, z_exponent=0.2, axis_phase_exponent=0.1)
    ops_ = list(p._decompose_([q]))
    assert ops_[0] == cirq.Z(q) ** (-0.1)
    assert ops_[1] == cirq.X(q) ** x
    assert ops_[2] == cirq.Z(q) ** (0.1 + 0.2)

def test_inverse_of_parameterized_gate_s0_78():
    x, z, a = sympy.symbols('x z a')
    p = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    inv = p ** (-1)
    assert inv.x_exponent == -x
    assert inv.z_exponent == -z
    assert sympy.simplify(inv.axis_phase_exponent - (z + a)) == 0
    assert cirq.is_parameterized(inv)

def test_pauli_expansion_unit_consistency_s0_79():
    g = PhasedXZGate(x_exponent=0.4, z_exponent=-0.6, axis_phase_exponent=0.25)
    exp = cirq.pauli_expansion(g)
    norm_sq = sum((abs(exp[k]) ** 2 for k in ['I', 'X', 'Y', 'Z']))
    assert norm_sq == pytest.approx(1.0, abs=1e-12)

def test_unitary_has_determinant_one_s0_80():
    for x, z, a in [(0.3, 0.2, 0.1), (1.0, 0.5, 0.25), (-0.7, 2.3, 1.9)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        det = np.linalg.det(cirq.unitary(g))
        assert abs(det) == pytest.approx(1.0, abs=1e-12)

def test_qasm_matches_qasm_ugate_format_s0_81():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    qasm = cirq.qasm(cirq.Circuit(g.on(q)))
    assert 'u3(pi*0.5,pi*1.5,pi*0.5)' in qasm

def test_canonical_clifford_consistency_with_has_stabilizer_s0_82():
    for x in [0.0, 0.5, 1.0, 1.5, 2.0, -1.0]:
        for z in [0.0, 0.5, 1.0]:
            for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
                g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
                c = g.canonical_clifford()
                if c is None:
                    assert not g._has_stabilizer_effect_()
                else:
                    assert g._has_stabilizer_effect_()
                    assert cirq.has_stabilizer_effect(c)
                    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(c))

def test_canonical_xza_mod_2_handles_zero_x_resets_a_s0_83():
    for a in [-3.3, 0.0, 0.7, 5.5]:
        x, z, a_out = _canonical_xza_mod_2(0.0, 0.4, a)
        assert x == 0.0
        assert a_out == 0.0
        assert z == pytest.approx(0.4)

def test_phase_by_multiple_values_s0_84():
    g = PhasedXZGate(x_exponent=0.4, z_exponent=-0.3, axis_phase_exponent=0.2)
    for phase in [0.0, 0.1, -0.25, 0.5]:
        pb = cirq.phase_by(g, phase, 0)
        assert pb.axis_phase_exponent == pytest.approx(0.2 + phase * 2)
        z = cirq.unitary(cirq.Z ** (phase * 2))
        np.testing.assert_allclose(cirq.unitary(pb), z @ cirq.unitary(g) @ z.conj().T, atol=1e-12)

def test_circuit_unitary_of_gate_matches_decomposed_s0_85():
    q = cirq.LineQubit(0)
    for x, z, a in [(0.2, 0.3, 0.4), (1.3, -0.5, 2.1), (0.0, 0.7, 0.2)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = cirq.Circuit(g.on(q))
        np.testing.assert_allclose(cirq.unitary(c).reshape(2, 2), cirq.unitary(g), atol=1e-12)
        d = cirq.Circuit(cirq.decompose(c))
        np.testing.assert_allclose(cirq.unitary(d).reshape(2, 2), cirq.unitary(g), atol=1e-12)

def test_value_equality_symbolic_does_not_canonicalize_modulo_period_s0_86():
    x = sympy.Symbol('x')
    p1 = PhasedXZGate(x_exponent=x, z_exponent=0.2, axis_phase_exponent=0.1)
    p2 = PhasedXZGate(x_exponent=x + 2, z_exponent=0.2, axis_phase_exponent=0.1)
    assert p1 != p2

def test_parameter_names_union_s0_87():
    x, y = sympy.symbols('x y')
    p = PhasedXZGate(x_exponent=x, z_exponent=y, axis_phase_exponent=x)
    assert cirq.parameter_names(p) == {'x', 'y'}

def test_resolve_parameters_gate_in_circuit_s0_88():
    q = cirq.LineQubit(0)
    x, z, a = sympy.symbols('x z a')
    p = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    c = cirq.Circuit(p.on(q))
    r = cirq.resolve_parameters(c, {'x': 0.5, 'z': 0.25, 'a': 0.1})
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    np.testing.assert_allclose(cirq.unitary(r).reshape(2, 2), cirq.unitary(g), atol=1e-12)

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

def _reference_pauli_expansion(U):
    """Exact Pauli decomposition: U = sum_P c_P P, c_P = Tr(P U)/2."""
    P = _pauli_matrices()
    return {k: np.trace(P[k] @ U) / 2.0 for k in ('I', 'X', 'Y', 'Z')}

def test_qsc_r1_pauli_expansion_closed_form_phase_sensitive_s1_1():
    """Verify the exact closed-form coefficients (including imaginary parts)."""
    x, z, a = (0.37, 0.73, 0.19)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = gate._pauli_expansion_()
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key, exp_val in expected.items():
        got = complex(expansion[key])
        np.testing.assert_allclose(got, complex(exp_val), rtol=1e-06, atol=1e-07)
        assert abs(got.imag) > 1e-06 or abs(got.real) > 1e-06

def test_qsc_r1_pauli_expansion_parameterized_returns_notimplemented_s1_2():
    """Parameterized gate must return NotImplemented from _pauli_expansion_."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r1_unitary_half_integer_x_branch_s1_3():
    """Exercise the x % 1 == 0.5 special branch in _unitary_."""
    for x in (0.5, 1.5, -0.5):
        gate = PhasedXZGate(x_exponent=x, z_exponent=0.3, axis_phase_exponent=0.2)
        U = cirq.unitary(gate)
        np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
        q = cirq.LineQubit(0)
        U_decomp = cirq.unitary(cirq.Circuit(gate._decompose_([q])))
        np.testing.assert_allclose(U, U_decomp, rtol=1e-06, atol=1e-07)

def test_qsc_r1_from_matrix_roundtrip_s1_4():
    """from_matrix must recover a gate whose unitary matches the input."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = PhasedXZGate.from_matrix(U)
    U_gate = cirq.unitary(gate)
    overlap = abs(np.trace(U.conj().T @ U_gate)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_by_shifts_axis_s1_5():
    """_phase_by_ must shift axis_phase_exponent by 2*phase_turns."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    phased = gate._phase_by_(0.25, 0)
    assert phased.axis_phase_exponent == pytest.approx(0.19 + 0.5)
    assert phased.x_exponent == 0.37
    assert phased.z_exponent == 0.73

def test_qsc_r1_parameter_resolution_and_complex_rejection_s1_6():
    """Resolve parameters; reject complex exponents."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    assert gate._is_parameterized_()
    assert gate._parameter_names_() == {'x', 'z', 'a'}
    assert not gate._has_unitary_()
    resolved = cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 0.37, 'z': 0.73, 'a': 0.19}))
    assert not resolved._is_parameterized_()
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 0.5 + 0.5j, 'z': 0.0, 'a': 0.0}))

def test_qsc_r1_canonical_xza_mod_2_helper_s1_7():
    """Directly exercise _canonical_xza_mod_2 on non-trivial inputs."""
    x, z, a = _canonical_xza_mod_2(0.37, 0.73, 0.19)
    assert 0.0 <= x <= 1.0
    assert 0.0 <= z < 2.0
    assert 0.0 <= a < 2.0
    x2, z2, a2 = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x2 == 1.0
    assert z2 == 0.0
    assert a2 == pytest.approx(0.25)
    x3, z3, a3 = _canonical_xza_mod_2(-0.37, 0.0, 0.0)
    assert x3 == pytest.approx(0.37)
    assert a3 == pytest.approx(1.0)

def test_qsc_r1_clifford_detection_and_canonical_clifford_s1_8():
    """Clifford gates detected; non-Clifford returns None."""
    cliff = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cliff._has_stabilizer_effect_()
    assert cliff.canonical_clifford() is not None
    non_cliff = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not non_cliff._has_stabilizer_effect_()
    assert non_cliff.canonical_clifford() is None
    param = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not param._has_stabilizer_effect_()
    for x, z, a in _clifford_as_phasedzx_params():
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert g._has_stabilizer_effect_()

def test_qsc_r1_with_z_exponent_and_repr_str_s1_9():
    """with_z_exponent, __repr__, __str__, diagram info."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g2 = gate.with_z_exponent(0.5)
    assert g2.z_exponent == 0.5
    assert g2.x_exponent == 0.37
    assert g2.axis_phase_exponent == 0.19
    r = repr(gate)
    assert 'PhasedXZGate' in r
    assert 'x_exponent=0.37' in r
    s = str(gate)
    assert 'PhXZ' in s
    info = cirq.circuit_diagram_info(gate)
    assert 'PhXZ' in info.wire_symbols[0]

def test_qsc_r1_json_roundtrip_s1_10():
    """JSON serialization round-trip preserves gate semantics."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    d = gate._json_dict_()
    assert d['x_exponent'] == 0.37
    assert d['z_exponent'] == 0.73
    assert d['axis_phase_exponent'] == 0.19
    restored = PhasedXZGate(**d)
    np.testing.assert_allclose(cirq.unitary(restored), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qasm_output_s1_11():
    """_qasm_ produces a valid QASM string for a non-trivial gate."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(cirq.Circuit(gate(q)))
    assert 'u3' in qasm or 'u(' in qasm or 'U' in qasm
    assert 'q[0]' in qasm

def test_qsc_r1_num_qubits_and_has_unitary_s1_12():
    """Basic structural properties."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert gate._num_qubits_() == 1
    assert gate._has_unitary_()
    assert cirq.num_qubits(gate) == 1

# === Segment 2 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_all_keys_exact_values_s2_1():
    """Exercise every key ('I','X','Y','Z') of _pauli_expansion_ and verify
    exact complex coefficients against the closed-form formula AND against
    the Pauli decomposition of the unitary matrix."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    expansion = gate._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'missing key {key}'
        val = expansion[key]
        assert isinstance(val, (complex, np.complexfloating))
    x_angle = np.pi * 0.37 / 2
    z_angle = np.pi * 0.73 / 2
    axis_angle = np.pi * 0.19
    phase = np.exp(1j * (x_angle + z_angle))
    cx, sx = (np.cos(x_angle), np.sin(x_angle))
    ref_I = phase * cx * np.cos(z_angle)
    ref_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    ref_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    ref_Z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(expansion['I'], ref_I, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expansion['X'], ref_X, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expansion['Y'], ref_Y, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expansion['Z'], ref_Z, rtol=1e-12, atol=1e-12)
    assert abs(ref_I) > 0.001
    assert abs(ref_X) > 0.001
    assert abs(ref_Y) > 0.001
    assert abs(ref_Z) > 0.001
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    reconstructed = expansion['I'] * I + expansion['X'] * X + expansion['Y'] * Y + expansion['Z'] * Z
    np.testing.assert_allclose(reconstructed, gate._unitary_(), rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s2_2():
    """Parameterized gate must return NotImplemented from _pauli_expansion_."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert g._pauli_expansion_() is NotImplemented

def test_qsc_r2_pauli_expansion_special_angles_s2_3():
    """At x=0 the X/Y coefficients vanish; at z=0 the Z coefficient vanishes."""
    g_z = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.3)
    exp_z = g_z._pauli_expansion_()
    np.testing.assert_allclose(exp_z['X'], 0.0, atol=1e-12)
    np.testing.assert_allclose(exp_z['Y'], 0.0, atol=1e-12)
    assert abs(exp_z['I']) > 0.001
    assert abs(exp_z['Z']) > 0.001
    g_x = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.3)
    exp_x = g_x._pauli_expansion_()
    np.testing.assert_allclose(exp_x['Z'], 0.0, atol=1e-12)
    assert abs(exp_x['I']) > 0.001
    assert abs(exp_x['X']) > 0.001
    assert abs(exp_x['Y']) > 0.001

def test_qsc_r2_unitary_matches_decomposition_and_zyz_s2_4():
    """_unitary_ must equal the product of the decomposed Z/X/Z gates and the
    ZYZ construction, for generic incommensurate angles."""
    a, x, z = (0.19, 0.37, 0.73)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    U = gate._unitary_()
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate._decompose_([q]))
    U_decomp = cirq.unitary(circuit)
    np.testing.assert_allclose(U, U_decomp, rtol=1e-10, atol=1e-10)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    U_ref = cirq.unitary(cirq.Z ** (a + z)) @ cirq.unitary(cirq.X ** x) @ cirq.unitary(cirq.Z ** (-a))
    np.testing.assert_allclose(U, U_ref, rtol=1e-10, atol=1e-10)
    z0, y, z1 = (0.23, 0.41, 0.67)
    g_zyz = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    U_zyz = g_zyz._unitary_()
    U_zyz_ref = cirq.unitary(cirq.Z ** z1) @ cirq.unitary(cirq.Y ** y) @ cirq.unitary(cirq.Z ** z0)
    np.testing.assert_allclose(U_zyz, U_zyz_ref, rtol=1e-10, atol=1e-10)

def test_qsc_r2_from_matrix_roundtrip_s2_5():
    """from_matrix(gate._unitary_()) must reproduce the same unitary (up to
    global phase) for a generic complex single-qubit unitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = PhasedXZGate.from_matrix(U)
    U_rec = gate._unitary_()
    overlap = abs(np.trace(U.conj().T @ U_rec)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r2_phase_by_covariance_s2_6():
    """_phase_by_ must shift axis_phase_exponent by 2*phase_turns and produce
    the corresponding conjugated unitary."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    phase_turns = 0.25
    g_phased = g._phase_by_(phase_turns, 0)
    assert g_phased.axis_phase_exponent == pytest.approx(0.19 + 2 * phase_turns)
    assert g_phased.x_exponent == g.x_exponent
    assert g_phased.z_exponent == g.z_exponent
    U = g._unitary_()
    U_phased = g_phased._unitary_()
    Z_rot = cirq.unitary(cirq.Z ** (2 * phase_turns))
    np.testing.assert_allclose(U_phased, Z_rot @ U @ Z_rot.conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_r2_canonical_preserves_unitary_s2_7():
    """_canonical() must preserve the unitary up to global phase."""
    for x, z, a in [(-0.37, 0.73, 0.19), (2.37, 0.73, 0.19), (1.0, 0.5, 0.3), (0.0, 0.5, 0.3), (0.5, 2.5, -0.7)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = g._canonical()
        U = g._unitary_()
        U_c = c._unitary_()
        overlap = abs(np.trace(U.conj().T @ U_c)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r2_canonical_xza_mod_2_boundaries_s2_8():
    """_canonical_xza_mod_2 must handle negative x, x>1, x==0, x==1 with z!=0."""
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)
    x, z, a = _canonical_xza_mod_2(0.0, 0.5, 0.7)
    assert x == 0.0
    assert a == 0.0
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == pytest.approx(1.0)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(0.25)

def test_qsc_r2_clifford_detection_and_canonical_clifford_s2_9():
    """_has_stabilizer_effect_ and canonical_clifford must correctly identify
    Clifford gates and reject non-Clifford gates."""
    g_cliff = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g_cliff._has_stabilizer_effect_() is True
    cc = g_cliff.canonical_clifford()
    assert cc is not None
    assert cc._has_stabilizer_effect_() is True
    g_non = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert g_non._has_stabilizer_effect_() is False
    assert g_non.canonical_clifford() is None
    g_param = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g_param._has_stabilizer_effect_() is False
    assert g_param.canonical_clifford() is None
    for x, z, a in _clifford_as_phasedzx_params():
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert g._has_stabilizer_effect_() is True

def test_qsc_r2_parameterization_resolution_and_errors_s2_10():
    """Parameter resolution must substitute symbols and reject complex values."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    assert g._is_parameterized_() is True
    assert g._has_unitary_() is False
    assert g._unitary_() is None
    assert g._parameter_names_() == {'x', 'z', 'a'}
    resolved = g._resolve_parameters_(cirq.ParamResolver({'x': 0.37, 'z': 0.73, 'a': 0.19}), recursive=False)
    assert resolved._is_parameterized_() is False
    assert resolved.x_exponent == pytest.approx(0.37)
    assert resolved.z_exponent == pytest.approx(0.73)
    assert resolved.axis_phase_exponent == pytest.approx(0.19)
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(cirq.ParamResolver({'x': 0.37 + 0.1j, 'z': 0.73, 'a': 0.19}), recursive=False)

def test_qsc_r2_with_z_exponent_and_repr_json_s2_11():
    """with_z_exponent, repr, and json round-trip must preserve parameters."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g2 = g.with_z_exponent(0.5)
    assert g2.z_exponent == pytest.approx(0.5)
    assert g2.x_exponent == g.x_exponent
    assert g2.axis_phase_exponent == g.axis_phase_exponent
    g_repr = eval(repr(g), {'cirq': cirq})
    assert g_repr == g
    d = g._json_dict_()
    assert d['x_exponent'] == pytest.approx(0.37)
    assert d['z_exponent'] == pytest.approx(0.73)
    assert d['axis_phase_exponent'] == pytest.approx(0.19)

def test_qsc_r2_qasm_and_diagram_s2_12():
    """_qasm_ and _circuit_diagram_info_ must produce valid output."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(cirq.Circuit(g(q)))
    assert 'u3' in qasm.lower() or 'u(' in qasm.lower()
    info = g._circuit_diagram_info_(cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT)
    assert 'PhXZ' in info
    assert 'a=' in info and 'x=' in info and ('z=' in info)

def test_qsc_r2_unitary_on_superposition_states_s2_13():
    """Gate action on |+> and |+i> must match the explicit matrix action."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    U = g._unitary_()
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(U @ plus, g._unitary_() @ plus, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U @ plus_i, g._unitary_() @ plus_i, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2), rtol=1e-10, atol=1e-10)

# === Segment 3 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pow_inverse_roundtrip_s3_1():
    """g ** -1 must be the exact inverse of g (up to global phase)."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g_inv = g ** (-1)
    U = g._unitary_()
    U_inv = g_inv._unitary_()
    np.testing.assert_allclose(U_inv @ U, np.eye(2), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(U @ U_inv, np.eye(2), rtol=1e-10, atol=1e-10)
    assert g ** 1 is g
    try:
        result = g ** 0.5
    except TypeError:
        result = NotImplemented
    assert result is NotImplemented

def test_qsc_r2_pauli_expansion_all_keys_exact_s3_2():
    """Exercise every Pauli expansion key ('I', 'X', 'Y', 'Z') and assert
    exact matrix/phase semantics of the returned coefficients."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    expansion = g._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'missing Pauli key {key!r}'
        coeff = expansion[key]
        assert isinstance(coeff, complex)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    U = g._unitary_()
    np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(expansion['I'], np.trace(U) / 2, rtol=1e-10, atol=1e-10)
    for key in ('X', 'Y', 'Z'):
        expected = np.trace(paulis[key] @ U) / 2
        np.testing.assert_allclose(expansion[key], expected, rtol=1e-10, atol=1e-10)
    assert abs(expansion['X']) > 1e-06 or abs(expansion['Y']) > 1e-06
