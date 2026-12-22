"""Comprehensive tests for cirq.ops.phased_x_z_gate."""

import math
import numpy as np
import pytest
import sympy

import cirq
from cirq.ops.phased_x_z_gate import (
    PhasedXZGate,
    _canonical_xza_mod_2,
    _clifford_as_phasedzx_params,
)


def expected_unitary(x, z, a):
    c = math.cos(math.pi * x / 2)
    s = math.sin(math.pi * x / 2)
    return np.array(
        [
            [
                np.exp(1j * np.pi * x / 2) * c,
                -1j * np.exp(1j * np.pi * (x / 2 - a)) * s,
            ],
            [
                -1j * np.exp(1j * np.pi * (x / 2 + z + a)) * s,
                np.exp(1j * np.pi * (x / 2 + z)) * c,
            ],
        ]
    )


def test_constructor_and_properties():
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=-0.125)
    assert g.x_exponent == 0.25
    assert g.z_exponent == 0.5
    assert g.axis_phase_exponent == -0.125
    assert g.num_qubits() == 1
    assert isinstance(g, cirq.Gate)


def test_constructor_keyword_only():
    with pytest.raises(TypeError):
        PhasedXZGate(0.25, 0.5, 0.0)  # type: ignore[misc]


def test_from_zyz_exponents():
    g = PhasedXZGate.from_zyz_exponents(z0=0.2, y=0.3, z1=0.4)
    assert isinstance(g, PhasedXZGate)
    assert g.x_exponent == 0.3
    assert g.axis_phase_exponent == pytest.approx(-0.2 + 0.5)
    assert g.z_exponent == pytest.approx(0.2 + 0.4)


def test_from_zyz_angles():
    z0, y, z1 = 0.3, 0.7, -0.2
    g = PhasedXZGate.from_zyz_angles(z0, y, z1)
    assert g.x_exponent == pytest.approx(y / np.pi)
    assert g.z_exponent == pytest.approx((z0 + z1) / np.pi)
    assert g.axis_phase_exponent == pytest.approx(-z0 / np.pi + 0.5)


@pytest.mark.parametrize(
    'z0,y,z1',
    [
        (0.0, 0.0, 0.0),
        (0.1, 0.2, 0.3),
        (np.pi / 2, np.pi, -np.pi / 3),
        (-0.7, 0.4, 1.2),
    ],
)
def test_from_zyz_angles_unitary_equivalence(z0, y, z1):
    g = PhasedXZGate.from_zyz_angles(z0, y, z1)
    q = cirq.LineQubit(0)
    expected = cirq.unitary(
        cirq.Circuit(cirq.rz(z0).on(q), cirq.ry(y).on(q), cirq.rz(z1).on(q))
    ).reshape(2, 2)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), expected)


@pytest.mark.parametrize(
    'z0,y,z1',
    [(0.0, 0.0, 0.0), (0.2, 0.3, 0.4), (-0.5, 1.0, 0.25), (1.3, -0.8, 0.9)],
)
def test_from_zyz_exponents_unitary_equivalence(z0, y, z1):
    g = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    q = cirq.LineQubit(0)
    expected = cirq.unitary(
        cirq.Circuit(
            cirq.ZPowGate(exponent=z0).on(q),
            cirq.YPowGate(exponent=y).on(q),
            cirq.ZPowGate(exponent=z1).on(q),
        )
    ).reshape(2, 2)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), expected)


@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.0, 0.0, 0.0),
        (0.25, 0.5, 0.125),
        (0.5, 0.0, 0.0),
        (1.0, 0.0, 0.25),
        (0.7, -1.2, 0.3),
        (-0.5, 0.2, 0.1),
        (1.5, 0.2, 0.1),
        (0.0, 0.5, 0.3),
        (2.0, 0.3, 0.4),
        (3.2, 4.5, -2.2),
    ],
)
def test_unitary_matches_formula(x, z, a):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    np.testing.assert_allclose(cirq.unitary(g), expected_unitary(x, z, a), atol=1e-12)


@pytest.mark.parametrize('x', [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5])
def test_unitary_exact_at_half_integer_x(x):
    g = PhasedXZGate(x_exponent=x, z_exponent=0.2, axis_phase_exponent=0.1)
    u = g._unitary_()
    # ucx should be exactly 0.5 +/- 0.5j (no tiny round-off errors)
    assert u[0, 0].real == 0.5
    assert u[0, 0].imag == 0.5 * ((-1) ** math.floor(x))
    np.testing.assert_allclose(u, expected_unitary(x, 0.2, 0.1), atol=1e-12)


def test_unitary_is_unitary():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=-0.81, axis_phase_exponent=0.23)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    assert abs(np.linalg.det(u)) == pytest.approx(1.0, abs=1e-12)


def test_has_unitary_and_parameterized():
    g = PhasedXZGate(x_exponent=0.2, z_exponent=0.3, axis_phase_exponent=0.4)
    assert cirq.has_unitary(g)
    assert g._has_unitary_()

    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.3, axis_phase_exponent=0.4)
    assert cirq.is_parameterized(p)
    assert not cirq.has_unitary(p)
    assert p._has_unitary_() is False
    assert p._unitary_() is None


def test_canonical_x_in_range():
    for x in [-5.3, -1.2, -0.1, 0.0, 0.3, 1.0, 1.7, 2.0, 4.9, 10.1]:
        c = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)._canonical()
        assert isinstance(c, PhasedXZGate)
        assert 0.0 <= c.x_exponent <= 1.0


def test_canonical_z_and_a_range():
    for z in [-5.3, -1.2, -0.1, 0.0, 0.3, 1.0, 1.7, 2.0, 4.9]:
        c = PhasedXZGate(x_exponent=0.3, z_exponent=z, axis_phase_exponent=0.2)._canonical()
        assert -1.0 < c.z_exponent <= 1.0
    for a in [-5.3, -1.2, -0.1, 0.0, 0.3, 1.0, 1.7, 2.0, 4.9]:
        c = PhasedXZGate(x_exponent=0.3, z_exponent=0.1, axis_phase_exponent=a)._canonical()
        assert -1.0 < c.axis_phase_exponent <= 1.0


def test_canonical_zero_x_makes_axis_phase_zero():
    c = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)._canonical()
    assert c.x_exponent == 0
    assert c.axis_phase_exponent == 0
    assert c.z_exponent == pytest.approx(0.3)
    c2 = PhasedXZGate(x_exponent=4.0, z_exponent=0.3, axis_phase_exponent=0.7)._canonical()
    assert c2.x_exponent == 0
    assert c2.axis_phase_exponent == 0


def test_canonical_180_degree_x_absorbs_z():
    c = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.2)._canonical()
    assert c.x_exponent == 1
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == pytest.approx(0.4)


def test_canonical_positive_x_greater_than_one():
    c = PhasedXZGate(x_exponent=1.7, z_exponent=0.0, axis_phase_exponent=0.2)._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.axis_phase_exponent == pytest.approx(-0.8)


def test_canonical_negative_x_flips_axis_phase():
    c = PhasedXZGate(x_exponent=-0.3, z_exponent=0.0, axis_phase_exponent=0.2)._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.axis_phase_exponent == pytest.approx(-0.8)


@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.3, 0.2, 0.1),
        (-0.3, 0.2, 0.1),
        (1.7, 0.2, 0.1),
        (1.0, 0.4, 0.2),
        (0.0, 0.4, 0.2),
        (3.5, 3.0, 5.3),
        (-4.1, -2.7, 8.9),
        (1.0, 0.0, 0.3),
    ],
)
def test_canonical_preserves_unitary_up_to_global_phase(x, z, a):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    c = g._canonical()
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(c))


def test_canonical_symbolic_x_unchanged():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.x_exponent == s
    assert c.z_exponent == 0.5
    assert c.axis_phase_exponent == 0.2
    # x==1 check is False for symbolic so z is not absorbed
    assert c.z_exponent == 0.5


def test_canonical_symbolic_z_unchanged():
    s = sympy.Symbol('z')
    g = PhasedXZGate(x_exponent=0.3, z_exponent=s, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.z_exponent == s
    assert c.x_exponent == 0.3
    assert c.axis_phase_exponent == 0.2


def test_canonical_symbolic_a_unchanged():
    s = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.1, axis_phase_exponent=s)
    c = g._canonical()
    assert c.axis_phase_exponent == s


def test_canonical_x_equals_one_with_symbolic_z():
    s = sympy.Symbol('z')
    g = PhasedXZGate(x_exponent=1.0, z_exponent=s, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.x_exponent == 1
    assert c.z_exponent == 0.0
    assert sympy.simplify(c.axis_phase_exponent - (s / 2 + 0.2)) == 0


def test_value_equality_canonical_equivalence():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    g2 = PhasedXZGate(x_exponent=1.5, z_exponent=2.25, axis_phase_exponent=1.125)
    assert g1 == g2
    assert cirq.approx_eq(g1, g2)
    assert hash(g1) == hash(g2)


def test_value_equality_symbolic():
    s = sympy.Symbol('x')
    p1 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.1)
    p2 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.1)
    p3 = PhasedXZGate(x_exponent=sympy.Symbol('y'), z_exponent=0.5, axis_phase_exponent=0.1)
    assert p1 == p2
    assert p1 != p3
    # parameterized gates compare raw exponents, not canonicalized
    assert p1._value_equality_values_() == (s, 0.5, 0.1)


def test_value_equality_approximate():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    g2 = PhasedXZGate(x_exponent=0.5 + 1e-9, z_exponent=0.25, axis_phase_exponent=0.125)
    assert g1 != g2
    assert cirq.approx_eq(g1, g2, atol=1e-8)


def test_not_equal_to_other_types():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g != cirq.XPowGate(exponent=0.5)
    assert g != "PhasedXZGate"


@pytest.mark.parametrize(
    'mat',
    [
        cirq.unitary(cirq.I),
        cirq.unitary(cirq.X),
        cirq.unitary(cirq.Y),
        cirq.unitary(cirq.Z),
        cirq.unitary(cirq.H),
        cirq.unitary(cirq.S),
        cirq.unitary(cirq.T),
        cirq.unitary(cirq.XPowGate(exponent=0.3)),
        cirq.testing.random_unitary(2, random_state=42),
        cirq.testing.random_unitary(2, random_state=7),
    ],
)
def test_from_matrix_round_trip(mat):
    g = PhasedXZGate.from_matrix(mat)
    assert isinstance(g, PhasedXZGate)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), mat)
    # from_matrix returns a canonical gate
    assert g == g._canonical()
    assert 0.0 <= g.x_exponent <= 1.0
    assert -1.0 < g.z_exponent <= 1.0
    assert -1.0 < g.axis_phase_exponent <= 1.0


def test_from_matrix_known_gates():
    assert PhasedXZGate.from_matrix(cirq.unitary(cirq.X)) == PhasedXZGate(
        x_exponent=1, z_exponent=0, axis_phase_exponent=0
    )
    assert PhasedXZGate.from_matrix(cirq.unitary(cirq.Z)) == PhasedXZGate(
        x_exponent=0, z_exponent=1, axis_phase_exponent=0
    )


def test_with_z_exponent():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    g2 = g.with_z_exponent(0.75)
    assert isinstance(g2, PhasedXZGate)
    assert g2.x_exponent == 0.3
    assert g2.z_exponent == 0.75
    assert g2.axis_phase_exponent == 0.1
    # original unchanged
    assert g.z_exponent == 0.2
    s = sympy.Symbol('z')
    assert g.with_z_exponent(s).z_exponent == s


def test_qasm():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    qasm = cirq.qasm(cirq.Circuit(g.on(q)))
    assert 'u3(' in qasm
    # lmda=0.5-a, theta=x, phi=z+a-0.5 -> u3(theta, phi+lmda?...) check via QasmUGate directly
    from cirq.circuits import qasm_output

    ugate = qasm_output.QasmUGate(lmda=0.5 - 0.1, theta=0.3, phi=0.2 + 0.1 - 0.5)
    expected = cirq.qasm(cirq.Circuit(ugate.on(q)))
    assert qasm.splitlines()[-1] == expected.splitlines()[-1]


# --- Additional coverage: decomposition, powers, phase_by, parameters, pauli, stabilizer ---


def test_decompose():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    ops_ = list(g._decompose_([q]))
    assert ops_ == [
        cirq.Z(q) ** -0.1,
        cirq.X(q) ** 0.3,
        cirq.Z(q) ** (0.1 + 0.2),
    ]
    # decompose protocol yields the same sequence
    assert cirq.decompose_once(g.on(q)) == ops_
    # unitary of decomposition agrees with the gate
    circuit = cirq.Circuit(cirq.decompose(g.on(q)))
    np.testing.assert_allclose(
        cirq.unitary(circuit).reshape(2, 2), cirq.unitary(g), atol=1e-12
    )


def test_decompose_skips_index_check():
    # _decompose_ only uses qubits[0]
    q0, q1 = cirq.LineQubit.range(2)
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=-0.1)
    ops_ = list(g._decompose_([q0, q1]))
    assert all(op.qubits == (q0,) for op in ops_)


def test_pow_one_returns_self():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert g**1 is g
    assert cirq.pow(g, 1) is g


def test_pow_negative_one():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    inv = g**-1
    assert isinstance(inv, PhasedXZGate)
    assert inv.x_exponent == -0.3
    assert inv.z_exponent == -0.2
    assert inv.axis_phase_exponent == pytest.approx(0.3)
    np.testing.assert_allclose(cirq.unitary(inv), cirq.unitary(g).conj().T, atol=1e-12)
    assert cirq.approx_eq(cirq.inverse(g), inv)


def test_pow_other_exponents_not_implemented():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert g.__pow__(2) is NotImplemented
    assert g.__pow__(0.5) is NotImplemented
    with pytest.raises(TypeError):
        _ = g**2


def test_parameterization_protocols():
    s = sympy.Symbol('x')
    assert not cirq.is_parameterized(
        PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    )
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=s, z_exponent=0.2, axis_phase_exponent=0.1))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=0.3, z_exponent=s, axis_phase_exponent=0.1))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=s))
    p = PhasedXZGate(x_exponent=s, z_exponent=0.2, axis_phase_exponent=0.1)
    assert p._is_parameterized_() is True
    assert p._parameter_names_() == {'x'}
    assert cirq.parameter_names(p) == {'x'}
    p2 = PhasedXZGate(
        x_exponent=s + sympy.Symbol('y'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=0
    )
    assert cirq.parameter_names(p2) == {'x', 'y', 'z'}


def test_resolve_parameters_basic():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=s('a'))
    r = cirq.resolve_parameters(p, {'x': 0.5, 'z': 0.25, 'a': 0.125})
    assert isinstance(r, PhasedXZGate)
    assert r.x_exponent == 0.5
    assert r.z_exponent == 0.25
    assert r.axis_phase_exponent == 0.125
    assert not cirq.is_parameterized(r)


def test_resolve_parameters_real_integer_types_converted_to_float():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=s('a'))
    r = cirq.resolve_parameters(
        p, {'x': 1, 'z': np.int64(2), 'a': np.float32(0.5)}
    )
    assert isinstance(r.x_exponent, float)
    assert isinstance(r.z_exponent, float)
    assert isinstance(r.axis_phase_exponent, float)
    assert r.x_exponent == 1.0
    assert r.z_exponent == 2.0
    assert r.axis_phase_exponent == pytest.approx(0.5)


def test_resolve_parameters_partial_leaves_symbolic():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=0.1)
    r = cirq.resolve_parameters(p, {'x': 0.5})
    assert r.x_exponent == 0.5
    assert r.z_exponent == s('z')
    assert cirq.is_parameterized(r)


def test_resolve_parameters_recursive():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=0.1)
    r_rec = cirq.resolve_parameters(p, {'x': 'y', 'y': 0.5}, recursive=True)
    assert r_rec.x_exponent == 0.5
    r_nonrec = cirq.resolve_parameters(p, {'x': 'y', 'y': 0.5}, recursive=False)
    assert r_nonrec.x_exponent == s('y')


def test_resolve_parameters_complex_raises():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=s('z'), axis_phase_exponent=s('a'))
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(p, {'x': 1j})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(p, {'z': 1 + 2j})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(p, {'a': 2j})


def test_resolve_parameters_multiple_complex_values():
    s = sympy.Symbol
    p = PhasedXZGate(x_exponent=s('x'), z_exponent=0, axis_phase_exponent=0)
    with pytest.raises(ValueError, match=r'Complex exponent \(1\+2j\) not allowed'):
        cirq.resolve_parameters(p, {'x': 1 + 2j})


def test_phase_by():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    pb = cirq.phase_by(g, 0.2, 0)
    assert isinstance(pb, PhasedXZGate)
    assert pb.x_exponent == 0.3
    assert pb.z_exponent == 0.2
    assert pb.axis_phase_exponent == pytest.approx(0.1 + 0.4)
    # phase_by(g, t) = Z^{2t} U Z^{-2t}
    z = cirq.unitary(cirq.Z ** 0.4)
    np.testing.assert_allclose(cirq.unitary(pb), z @ cirq.unitary(g) @ z.conj().T, atol=1e-12)


def test_phase_by_wrong_qubit_index_raises():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    with pytest.raises(AssertionError):
        cirq.phase_by(g, 0.2, 1)


def test_pauli_expansion():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    exp = cirq.pauli_expansion(g)
    assert set(exp.keys()) == {'I', 'X', 'Y', 'Z'}
    paulis = {
        'I': np.eye(2),
        'X': np.array([[0, 1], [1, 0]]),
        'Y': np.array([[0, -1j], [1j, 0]]),
        'Z': np.array([[1, 0], [0, -1]]),
    }
    reconstructed = sum(exp[k] * paulis[k] for k in exp)
    np.testing.assert_allclose(reconstructed, cirq.unitary(g), atol=1e-12)


def test_pauli_expansion_of_identity_like_gate():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    exp = cirq.pauli_expansion(g)
    assert exp['I'] == pytest.approx(1.0)
    assert exp['X'] == pytest.approx(0.0, abs=1e-12)
    assert exp['Y'] == pytest.approx(0.0, abs=1e-12)
    assert exp['Z'] == pytest.approx(0.0, abs=1e-12)


def test_pauli_expansion_parameterized_returns_not_implemented():
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert p._pauli_expansion_() is NotImplemented
    with pytest.raises(TypeError):
        cirq.pauli_expansion(p)


def test_circuit_diagram_info_and_str():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols == ('PhXZ(a=0.1,x=0.3,z=0.2)',)
    assert str(g) == 'PhXZ(a=0.1,x=0.3,z=0.2)'
    q = cirq.LineQubit(0)
    cirq.testing.assert_has_diagram(
        cirq.Circuit(g.on(q)), '0: ───PhXZ(a=0.1,x=0.3,z=0.2)───'
    )


def test_repr_and_eval_round_trip():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert repr(g) == (
        'cirq.PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.3, z_exponent=0.2)'
    )
    assert cirq.approx_eq(eval(repr(g), {'cirq': cirq}), g)
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.1)
    assert "x_exponent=sympy.Symbol('x')" in repr(p)
    assert cirq.approx_eq(eval(repr(p), {'cirq': cirq, 'sympy': sympy}), p)


def test_json_round_trip():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    json_text = cirq.to_json(g)
    restored = cirq.read_json(json_text=json_text)
    assert isinstance(restored, PhasedXZGate)
    assert restored == g
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.2, axis_phase_exponent=0.1)
    restored_p = cirq.read_json(json_text=cirq.to_json(p))
    assert restored_p == p


def test_json_dict_contents():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    d = g._json_dict_()
    assert d == {
        'axis_phase_exponent': 0.1,
        'x_exponent': 0.3,
        'z_exponent': 0.2,
    }


@pytest.mark.parametrize(
    'x,z,a,expected',
    [
        (0.0, 0.0, 0.0, True),
        (0.5, 0.0, 0.0, True),
        (0.5, 0.0, 0.5, True),
        (0.5, 0.5, 0.0, True),
        (1.0, 0.0, 0.25, True),
        (1.0, 0.0, 0.5, True),
        (0.0, 0.5, 0.0, True),
        (0.0, 1.0, 0.0, True),
        (0.5, 0.5, 0.5, True),
        (1.0, 0.0, 0.75, True),
        (0.0, 0.0, 0.5, True),  # axis irrelevant when x==0
        (1.0, 0.5, 0.2, False),  # x=1 shifts a to 0.45, which is not a Clifford parameter
        (0.25, 0.0, 0.0, False),
        (0.5, 0.25, 0.0, False),
        (0.3, 0.2, 0.1, False),
        (0.5, 0.0, 0.25, False),
        (1.0, 0.0, 0.2, False),
    ],
)
def test_has_stabilizer_effect(x, z, a, expected):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.has_stabilizer_effect(g) is expected
    assert g._has_stabilizer_effect_() is expected


def test_has_stabilizer_effect_parameterized_false():
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not p._has_stabilizer_effect_()
    assert not cirq.has_stabilizer_effect(p)


def test_has_stabilizer_effect_within_tolerance():
    # Values rounded to 2 decimal places within 1e-8 tolerance are accepted.
    g = PhasedXZGate(x_exponent=0.5 + 1e-9, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    assert cirq.has_stabilizer_effect(g)
    g_far = PhasedXZGate(x_exponent=0.5 + 1e-4, z_exponent=0.5, axis_phase_exponent=0.0)
    assert not g_far._has_stabilizer_effect_()


def test_has_stabilizer_effect_modulo_2():
    g = PhasedXZGate(x_exponent=2.5, z_exponent=2.0, axis_phase_exponent=2.0)
    assert g._has_stabilizer_effect_()
    g2 = PhasedXZGate(x_exponent=-1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g2._has_stabilizer_effect_()


def test_canonical_clifford_returns_none_for_non_clifford():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert g.canonical_clifford() is None


def test_canonical_clifford_returns_self_if_already_canonical():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    assert g.canonical_clifford() is g


def test_canonical_clifford_canonicalizes_noncanonical_clifford():
    g = PhasedXZGate(x_exponent=2.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    c = g.canonical_clifford()
    assert c is not g
    assert isinstance(c, PhasedXZGate)
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == (0.0, 0.0, 0.0)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(c))


def test_canonical_clifford_rounds_within_tolerance():
    g = PhasedXZGate(x_exponent=0.5 + 1e-9, z_exponent=0.5, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == (0.5, 0.5, 0.0)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(c))


def test_canonical_xza_mod_2_helper():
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


def test_canonical_xza_mod_2_consistent_with_canonical():
    for x in [-3.4, -0.7, 0.0, 0.25, 1.0, 1.6, 2.3]:
        for z in [-2.5, -0.3, 0.0, 0.5, 1.2, 3.1]:
            for a in [-1.7, 0.0, 0.33, 1.0, 2.8]:
                g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
                c = g._canonical()
                cx, cz, ca = _canonical_xza_mod_2(x, z, a)
                assert cx == pytest.approx(c.x_exponent)
                assert cz == pytest.approx(c.z_exponent % 2)
                assert ca == pytest.approx(c.axis_phase_exponent % 2)


def test_clifford_params_cache_and_contents():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.25) in params
    assert (0.3, 0.2, 0.1) not in params
    # cached function returns identical object on repeated calls
    assert _clifford_as_phasedzx_params() is params


def test_circuit_with_parameterized_gate():
    q = cirq.LineQubit(0)
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    circuit = cirq.Circuit(p.on(q))
    assert cirq.is_parameterized(circuit)
    resolved = cirq.resolve_parameters(circuit, {'x': 0.5})
    np.testing.assert_allclose(
        cirq.unitary(resolved).reshape(2, 2), cirq.unitary(cirq.X**0.5), atol=1e-12
    )


def test_global_phase_equivalence_for_equivalent_params():
    # x + 2, z + 2, a + 2 should give the same gate
    g1 = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=2.3, z_exponent=2.2, axis_phase_exponent=2.1)
    np.testing.assert_allclose(cirq.unitary(g1), cirq.unitary(g2), atol=1e-12)


def test_gate_is_diagrammable_in_circuit():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    circuit = cirq.Circuit(g.on(q))
    assert circuit == cirq.Circuit(g.on(q))
    assert len(circuit) == 1


def test_qasm_selection_branch_direct_call():
    from cirq.circuits import qasm_output

    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    out = PhasedXZGate._qasm_(g, args, (q,))
    ugate = qasm_output.QasmUGate(lmda=0.5 - 0.1, theta=0.3, phi=0.2 + 0.1 - 0.5)
    expected = ugate._qasm_((q,), args)
    assert out == expected


def test_from_matrix_ignores_global_phase():
    u = cirq.unitary(cirq.XPowGate(exponent=0.3))
    g1 = PhasedXZGate.from_matrix(u)
    g2 = PhasedXZGate.from_matrix(1j * u)
    assert g1 == g2


# --- Refinement pass: edge cases and stronger invariants ---


def test_num_qubits_protocol():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert cirq.num_qubits(g) == 1
    assert g.num_qubits() == 1


def test_gate_on_requires_single_qubit():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        _ = g.on(q0, q1)


def test_canonical_of_integers_keeps_integer_types():
    # For integer exponents, the modulo/modification arithmetic keeps int types.
    c = PhasedXZGate(x_exponent=0, z_exponent=1, axis_phase_exponent=0)._canonical()
    assert c.x_exponent == 0
    assert c.z_exponent == 1
    assert c.axis_phase_exponent == 0
    assert isinstance(c.x_exponent, int)
    assert isinstance(c.z_exponent, int)
    assert isinstance(c.axis_phase_exponent, int)


def test_value_equality_values_are_periodic_values():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    vals = g._value_equality_values_()
    assert len(vals) == 3
    assert all(isinstance(v, cirq.PeriodicValue) for v in vals)
    assert vals[0].value == pytest.approx(0.3)
    assert vals[0].period == 2
    assert vals[1].period == 2
    assert vals[2].period == 2


def test_equality_is_periodic_in_exponents():
    # Periodicity holds up to floating-point round-off (the value equality uses
    # approximate comparison), so use approx_eq rather than exact ==.
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    assert cirq.approx_eq(
        g, PhasedXZGate(x_exponent=0.3 + 2, z_exponent=0.2, axis_phase_exponent=0.1)
    )
    assert cirq.approx_eq(
        g, PhasedXZGate(x_exponent=0.3, z_exponent=0.2 - 2, axis_phase_exponent=0.1)
    )
    assert cirq.approx_eq(
        g, PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1 + 2)
    )
    # Exact equality holds when values remain exactly equal after canonicalization.
    assert g == PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)


def test_equal_gates_have_same_unitary():
    g1 = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=0.3 + 4, z_exponent=0.2 - 2, axis_phase_exponent=0.1 + 6)
    assert cirq.approx_eq(g1, g2)
    np.testing.assert_allclose(cirq.unitary(g1), cirq.unitary(g2), atol=1e-9)


@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.5, 0.0, 0.0),
        (0.5, 0.0, 0.5),
        (0.5, 0.0, 1.0),
        (0.5, 0.5, 0.0),
        (1.0, 0.0, 0.25),
        (1.0, 0.0, 0.5),
        (1.0, 0.0, 0.75),
    ],
)
def test_clifford_gates_match_clifford_tableau(x, z, a):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.has_stabilizer_effect(g)
    # A Clifford gate maps Pauli strings to Pauli strings (up to sign).
    for pauli in [cirq.X, cirq.Y, cirq.Z]:
        u = cirq.unitary(g)
        conj = u @ cirq.unitary(pauli) @ u.conj().T
        # Each conjugated Pauli should match +/- one of X/Y/Z
        matches = [
            np.isclose(conj, s * cirq.unitary(p)).all()
            for p in [cirq.X, cirq.Y, cirq.Z]
            for s in [1, -1]
        ]
        assert any(matches)


def test_from_matrix_canonical_for_identity():
    g = PhasedXZGate.from_matrix(np.eye(2))
    assert g.x_exponent == pytest.approx(0.0, abs=1e-12)
    assert g.z_exponent == pytest.approx(0.0, abs=1e-12)
    assert g.axis_phase_exponent == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_from_matrix_random_round_trip(seed):
    u = cirq.testing.random_unitary(2, random_state=seed)
    g = PhasedXZGate.from_matrix(u)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), u)
    # forward round trip: from_matrix(unitary(g)) reproduces g up to floating-point jitter
    assert cirq.approx_eq(PhasedXZGate.from_matrix(cirq.unitary(g)), g, atol=1e-7)


def test_with_z_exponent_preserves_type_and_canonicity():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    g2 = g.with_z_exponent(0.2)
    assert g2 == g
    assert g2 is not g


def test_decompose_parameterized_gate():
    q = cirq.LineQubit(0)
    x = sympy.Symbol('x')
    p = PhasedXZGate(x_exponent=x, z_exponent=0.2, axis_phase_exponent=0.1)
    ops_ = list(p._decompose_([q]))
    assert ops_[0] == cirq.Z(q) ** -0.1
    assert ops_[1] == cirq.X(q) ** x
    assert ops_[2] == cirq.Z(q) ** (0.1 + 0.2)


def test_inverse_of_parameterized_gate():
    x, z, a = sympy.symbols('x z a')
    p = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    inv = p**-1
    assert inv.x_exponent == -x
    assert inv.z_exponent == -z
    assert sympy.simplify(inv.axis_phase_exponent - (z + a)) == 0
    assert cirq.is_parameterized(inv)


def test_pauli_expansion_unit_consistency():
    # The Pauli expansion coefficient vector satisfies Tr(P^2)=2 norms
    g = PhasedXZGate(x_exponent=0.4, z_exponent=-0.6, axis_phase_exponent=0.25)
    exp = cirq.pauli_expansion(g)
    norm_sq = sum(abs(exp[k]) ** 2 for k in ['I', 'X', 'Y', 'Z'])
    # For 2x2 with Paulis Tr(P_i P_j)=2 delta_ij; sum |c|^2 * 2 = Tr(U^dag U) = 2
    assert norm_sq == pytest.approx(1.0, abs=1e-12)


def test_unitary_has_determinant_one():
    for x, z, a in [(0.3, 0.2, 0.1), (1.0, 0.5, 0.25), (-0.7, 2.3, 1.9)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        det = np.linalg.det(cirq.unitary(g))
        assert abs(det) == pytest.approx(1.0, abs=1e-12)


def test_qasm_matches_qasm_ugate_format():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    qasm = cirq.qasm(cirq.Circuit(g.on(q)))
    # u3(pi*theta, pi*phi, pi*lmda) where theta=0.5, phi=0+0-0.5=-0.5 (printed mod 2 as 1.5), lmda=0.5
    assert 'u3(pi*0.5,pi*1.5,pi*0.5)' in qasm


def test_canonical_clifford_consistency_with_has_stabilizer():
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
                    assert cirq.allclose_up_to_global_phase(
                        cirq.unitary(g), cirq.unitary(c)
                    )


def test_canonical_xza_mod_2_handles_zero_x_resets_a():
    for a in [-3.3, 0.0, 0.7, 5.5]:
        x, z, a_out = _canonical_xza_mod_2(0.0, 0.4, a)
        assert x == 0.0
        assert a_out == 0.0
        assert z == pytest.approx(0.4)


def test_phase_by_multiple_values():
    g = PhasedXZGate(x_exponent=0.4, z_exponent=-0.3, axis_phase_exponent=0.2)
    for phase in [0.0, 0.1, -0.25, 0.5]:
        pb = cirq.phase_by(g, phase, 0)
        assert pb.axis_phase_exponent == pytest.approx(0.2 + phase * 2)
        z = cirq.unitary(cirq.Z ** (phase * 2))
        np.testing.assert_allclose(
            cirq.unitary(pb), z @ cirq.unitary(g) @ z.conj().T, atol=1e-12
        )


def test_circuit_unitary_of_gate_matches_decomposed():
    q = cirq.LineQubit(0)
    for x, z, a in [(0.2, 0.3, 0.4), (1.3, -0.5, 2.1), (0.0, 0.7, 0.2)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = cirq.Circuit(g.on(q))
        np.testing.assert_allclose(
            cirq.unitary(c).reshape(2, 2), cirq.unitary(g), atol=1e-12
        )
        d = cirq.Circuit(cirq.decompose(c))
        np.testing.assert_allclose(
            cirq.unitary(d).reshape(2, 2), cirq.unitary(g), atol=1e-12
        )


def test_value_equality_symbolic_does_not_canonicalize_modulo_period():
    x = sympy.Symbol('x')
    p1 = PhasedXZGate(x_exponent=x, z_exponent=0.2, axis_phase_exponent=0.1)
    p2 = PhasedXZGate(x_exponent=x + 2, z_exponent=0.2, axis_phase_exponent=0.1)
    # Parameterized gates compare raw symbolic exponents.
    assert p1 != p2


def test_parameter_names_union():
    x, y = sympy.symbols('x y')
    p = PhasedXZGate(x_exponent=x, z_exponent=y, axis_phase_exponent=x)
    assert cirq.parameter_names(p) == {'x', 'y'}


def test_resolve_parameters_gate_in_circuit():
    q = cirq.LineQubit(0)
    x, z, a = sympy.symbols('x z a')
    p = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    c = cirq.Circuit(p.on(q))
    r = cirq.resolve_parameters(c, {'x': 0.5, 'z': 0.25, 'a': 0.1})
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    np.testing.assert_allclose(
        cirq.unitary(r).reshape(2, 2), cirq.unitary(g), atol=1e-12
    )
