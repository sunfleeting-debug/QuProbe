"""Unit tests for cirq.ops.phased_x_z_gate."""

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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _doc_unitary(x, z, a):
    """The unitary formula documented in PhasedXZGate's docstring."""
    return np.array(
        [
            [
                np.exp(1j * np.pi * x / 2) * np.cos(np.pi * x / 2),
                -1j * np.exp(1j * np.pi * (x / 2 - a)) * np.sin(np.pi * x / 2),
            ],
            [
                -1j * np.exp(1j * np.pi * (x / 2 + z + a)) * np.sin(np.pi * x / 2),
                np.exp(1j * np.pi * (x / 2 + z)) * np.cos(np.pi * x / 2),
            ],
        ]
    )


def _z_pow(t):
    return np.diag([1.0, np.exp(1j * np.pi * t)])


def _x_pow(t):
    # Matches cirq.X**t == e^{i pi t/2} exp(-i pi t X/2).
    c = np.cos(np.pi * t / 2)
    s = np.sin(np.pi * t / 2)
    return np.exp(1j * np.pi * t / 2) * np.array([[c, -1j * s], [-1j * s, c]])


def _y_pow(t):
    # Matches cirq.Y**t == e^{i pi t/2} exp(-i pi t Y/2).
    c = np.cos(np.pi * t / 2)
    s = np.sin(np.pi * t / 2)
    return np.exp(1j * np.pi * t / 2) * np.array([[c, -s], [s, c]])


def _rz(theta):
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])


def _ry(theta):
    return np.array(
        [
            [np.cos(theta / 2), -np.sin(theta / 2)],
            [np.sin(theta / 2), np.cos(theta / 2)],
        ]
    )


def _gate(x=0.5, z=0.25, a=0.125):
    return PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)


# ---------------------------------------------------------------------------
# Construction & properties
# ---------------------------------------------------------------------------


def test_constructor_and_properties():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.125
    assert g.num_qubits() == 1


def test_constructor_is_keyword_only():
    with pytest.raises(TypeError):
        PhasedXZGate(0.5, 0.25, 0.125)  # type: ignore[misc]


def test_constructor_accepts_sympy_symbols():
    x, z, a = sympy.symbols('x z a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert g.x_exponent is x
    assert g.z_exponent is z
    assert g.axis_phase_exponent is a


def test_constructor_accepts_ints_and_numpy_scalars():
    g = PhasedXZGate(
        x_exponent=1, z_exponent=np.float64(0.25), axis_phase_exponent=np.int64(0)
    )
    assert g.x_exponent == 1
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0


# ---------------------------------------------------------------------------
# Unitary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.5, 0.25, 0.125),
        (0.3, 0.2, 0.1),
        (1.0, 0.0, 0.0),
        (0.0, 0.4, 0.2),
        (1.0, 0.5, 0.25),
        (0.7, -0.3, 0.9),
        (-0.4, 0.6, -0.2),
        (2.3, 1.7, 0.4),
    ],
)
def test_unitary_matches_documented_formula(x, z, a):
    g = _gate(x, z, a)
    np.testing.assert_allclose(cirq.unitary(g), _doc_unitary(x, z, a), atol=1e-12)


@pytest.mark.parametrize(
    'x,z,a',
    [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (1.0, 0.5, 0.25), (-0.4, 0.6, -0.2)],
)
def test_unitary_matches_zxz_product(x, z, a):
    g = _gate(x, z, a)
    expected = _z_pow(z) @ _z_pow(a) @ _x_pow(x) @ _z_pow(-a)
    np.testing.assert_allclose(cirq.unitary(g), expected, atol=1e-12)


@pytest.mark.parametrize('x,z,a', [(0.5, 0.25, 0.125), (0.31, 0.77, -0.42), (1.0, 0.0, 0.3)])
def test_unitary_is_unitary(x, z, a):
    u = cirq.unitary(_gate(x, z, a))
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-12)


@pytest.mark.parametrize('x', [0.5, 1.5, -0.5, 2.5, 3.5, -1.5])
def test_unitary_half_integer_x_has_no_roundoff(x):
    """Half-integer x should give exact cos/sin values (no 1e-17 noise)."""
    g = _gate(x, 0.0, 0.0)
    u = cirq.unitary(g)
    expected = _x_pow(x)
    np.testing.assert_allclose(u, expected, atol=1e-15)
    # Diagonal entries should be exactly 0.5 +/- 0.5j, no tiny real/imag residue.
    assert u[0, 0] == 0.5 + 0.5j * (-1) ** math.floor(x)


def test_unitary_identity_gate():
    g = _gate(0.0, 0.0, 0.0)
    np.testing.assert_allclose(cirq.unitary(g), np.eye(2), atol=1e-15)


def test_unitary_x_gate():
    g = _gate(1.0, 0.0, 0.0)
    np.testing.assert_allclose(cirq.unitary(g), cirq.unitary(cirq.X), atol=1e-15)


def test_unitary_z_gate():
    g = _gate(0.0, 1.0, 0.0)
    np.testing.assert_allclose(cirq.unitary(g), cirq.unitary(cirq.Z), atol=1e-15)


def test_unitary_parameterized_returns_none():
    g = PhasedXZGate(
        x_exponent=sympy.Symbol('x'), z_exponent=0.25, axis_phase_exponent=0.125
    )
    assert g._unitary_() is None
    assert not cirq.has_unitary(g)
    with pytest.raises(TypeError):
        cirq.unitary(g)


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x,z,a',
    [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (1.0, 0.0, 0.0), (-0.4, 0.6, -0.2)],
)
def test_decompose_matches_unitary(x, z, a):
    q = cirq.LineQubit(0)
    g = _gate(x, z, a)
    ops = list(cirq.decompose_once(g(q)))
    assert len(ops) == 3
    np.testing.assert_allclose(
        cirq.unitary(cirq.Circuit(ops)), cirq.unitary(g), atol=1e-12
    )


def test_decompose_structure():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    ops = list(g._decompose_([q]))
    assert ops == [
        (cirq.Z**-0.125).on(q),
        (cirq.X**0.5).on(q),
        (cirq.Z**0.375).on(q),
    ]


def test_decompose_parameterized():
    q = cirq.LineQubit(0)
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    ops = list(g._decompose_([q]))
    assert ops == [(cirq.Z**-0.125).on(q), (cirq.X**x).on(q), (cirq.Z**0.375).on(q)]


# ---------------------------------------------------------------------------
# from_zyz_angles / from_zyz_exponents
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'z0,y,z1',
    [
        (0.3, 0.7, 1.1),
        (0.0, 0.5, 0.0),
        (1.0, 0.0, 0.0),
        (0.2, 1.3, -0.4),
        (np.pi / 2, np.pi / 2, np.pi / 2),
    ],
)
def test_from_zyz_angles_matches_rz_ry_rz(z0, y, z1):
    g = PhasedXZGate.from_zyz_angles(z0, y, z1)
    u = cirq.unitary(g)
    target = _rz(z1) @ _ry(y) @ _rz(z0)
    # Equal up to a global phase.
    phase = np.vdot(target, u) / np.vdot(target, target)
    np.testing.assert_allclose(u, phase * target, atol=1e-12)


def test_from_zyz_exponents_exact_parameters():
    g = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.2, z1=0.3)
    assert g.axis_phase_exponent == pytest.approx(-0.1 + 0.5)
    assert g.x_exponent == 0.2
    assert g.z_exponent == pytest.approx(0.1 + 0.3)


def test_from_zyz_angles_is_consistent_with_from_zyz_exponents():
    z0, y, z1 = 0.3, 0.7, 1.1
    g1 = PhasedXZGate.from_zyz_angles(z0, y, z1)
    g2 = PhasedXZGate.from_zyz_exponents(z0 / np.pi, y / np.pi, z1 / np.pi)
    assert g1 == g2


def test_from_zyz_exponents_matches_z_y_z():
    z0, y, z1 = 0.1, 0.2, 0.3
    g = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    # Z^{z0} Y^y Z^{z1} in time order is Z^{z1} Y^y Z^{z0} as a matrix product.
    expected = _z_pow(z1) @ _y_pow(y) @ _z_pow(z0)
    np.testing.assert_allclose(cirq.unitary(g), expected, atol=1e-12)


# ---------------------------------------------------------------------------
# from_matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'mat',
    [
        np.eye(2, dtype=complex),
        cirq.unitary(cirq.X),
        cirq.unitary(cirq.Y),
        cirq.unitary(cirq.Z),
        cirq.unitary(cirq.H),
        cirq.unitary(cirq.T),
        cirq.unitary(cirq.S),
        cirq.unitary(cirq.X**0.3),
        cirq.unitary(cirq.Z**0.4),
    ],
)
def test_from_matrix_roundtrip(mat):
    g = PhasedXZGate.from_matrix(mat)
    u = cirq.unitary(g)
    phase = np.vdot(mat, u) / np.vdot(mat, mat)
    np.testing.assert_allclose(u, phase * mat, atol=1e-8)


def test_from_matrix_random_unitaries():
    rng = np.random.RandomState(1234)
    for _ in range(10):
        mat = cirq.testing.random_unitary(2, random_state=rng)
        g = PhasedXZGate.from_matrix(mat)
        u = cirq.unitary(g)
        phase = np.vdot(mat, u) / np.vdot(mat, mat)
        np.testing.assert_allclose(u, phase * mat, atol=1e-8)


def test_from_matrix_returns_canonical_gate():
    g = PhasedXZGate.from_matrix(cirq.unitary(cirq.H))
    c = g._canonical()
    assert g == c
    assert g.x_exponent == c.x_exponent
    assert g.z_exponent == c.z_exponent
    assert g.axis_phase_exponent == c.axis_phase_exponent


def test_from_matrix_of_gate_unitary_recovers_canonical_gate():
    for x, z, a in [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (0.7, -0.3, 0.9)]:
        g = _gate(x, z, a)
        recovered = PhasedXZGate.from_matrix(cirq.unitary(g))
        assert cirq.approx_eq(recovered, g._canonical(), atol=1e-8)


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x,z,a,expected',
    [
        (0.5, 0.25, 0.125, (0.5, 0.25, 0.125)),
        (-0.5, 0.25, 0.125, (0.5, 0.25, -0.875)),
        (2.5, 0.25, 0.125, (0.5, 0.25, 0.125)),
        (0.0, 0.25, 0.125, (0.0, 0.25, 0.0)),
        (1.0, 0.25, 0.125, (1.0, 0.0, 0.25)),
        (1.0, 0.0, 0.125, (1.0, 0.0, 0.125)),
        (-1.0, 0.5, 0.25, (1.0, 0.0, -0.5)),
        (1.5, 0.25, 0.125, (0.5, 0.25, -0.875)),
        (0.5, 2.25, 0.125, (0.5, 0.25, 0.125)),
        (0.5, 0.25, 2.125, (0.5, 0.25, 0.125)),
        (0.5, 0.25, -2.125, (0.5, 0.25, -0.125)),
        (0.5, -0.25, 0.125, (0.5, -0.25, 0.125)),
        (2.0, 0.25, 0.125, (0.0, 0.25, 0.0)),
        (0.5, 1.0, 0.125, (0.5, 1.0, 0.125)),
        (0.5, -1.0, 0.125, (0.5, 1.0, 0.125)),
        (0.5, 0.0, 0.125, (0.5, 0.0, 0.125)),
        (0.5, 0.0, -0.125, (0.5, 0.0, -0.125)),
    ],
)
def test_canonical(x, z, a, expected):
    c = _gate(x, z, a)._canonical()
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == pytest.approx(expected)


@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.5, 0.25, 0.125),
        (-0.5, 0.25, 0.125),
        (2.5, 0.25, 0.125),
        (1.0, 0.25, 0.125),
        (0.5, 2.25, 0.125),
        (0.5, 0.25, -2.125),
        (1.5, 0.25, 0.125),
    ],
)
def test_canonical_preserves_unitary_up_to_global_phase(x, z, a):
    g = _gate(x, z, a)
    c = g._canonical()
    assert cirq.equal_up_to_global_phase(cirq.unitary(c), cirq.unitary(g))


def test_canonical_is_idempotent():
    for x, z, a in [(0.5, 0.25, 0.125), (-0.5, 0.25, 0.125), (1.0, 0.25, 0.125)]:
        c = _gate(x, z, a)._canonical()
        c2 = c._canonical()
        assert (c2.x_exponent, c2.z_exponent, c2.axis_phase_exponent) == pytest.approx(
            (c.x_exponent, c.z_exponent, c.axis_phase_exponent)
        )


def test_canonical_leaves_sympy_expressions_untouched():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    c = g._canonical()
    assert c.x_exponent == x
    assert c.z_exponent == 0.25
    assert c.axis_phase_exponent == 0.125


def test_canonical_with_sympy_z_and_x_equal_one():
    z = sympy.Symbol('z')
    g = PhasedXZGate(x_exponent=1, z_exponent=z, axis_phase_exponent=0.125)
    c = g._canonical()
    assert c.x_exponent == 1
    assert c.z_exponent == 0
    assert sympy.simplify(c.axis_phase_exponent - (z / 2 + 0.125)) == 0


# ---------------------------------------------------------------------------
# _canonical_xza_mod_2 helper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x,z,a,expected',
    [
        (0, 0, 0, (0, 0, 0)),
        (0.5, 0.5, 0, (0.5, 0.5, 0)),
        (1, 0.25, 0.125, (1, 0, 0.25)),
        (-0.5, 0.25, 0.125, (0.5, 0.25, 1.125)),
        (2.5, 0.25, 0.125, (0.5, 0.25, 0.125)),
        (0, 0.5, 0.3, (0, 0.5, 0)),
        (1, 0, 0.25, (1, 0, 0.25)),
        (0.5, -0.5, 0.5, (0.5, 1.5, 0.5)),
        (1.5, 0.25, 0.125, (0.5, 0.25, 1.125)),
    ],
)
def test_canonical_xza_mod_2(x, z, a, expected):
    assert _canonical_xza_mod_2(x, z, a) == pytest.approx(expected)


def test_canonical_xza_mod_2_consistent_with_gate_canonical():
    for x, z, a in [
        (0.5, 0.25, 0.125),
        (-0.5, 0.25, 0.125),
        (1.0, 0.25, 0.125),
        (0.5, 2.25, 0.125),
        (2.5, 0.25, 0.125),
    ]:
        c = _gate(x, z, a)._canonical()
        x2, z2, a2 = _canonical_xza_mod_2(x, z, a)
        assert x2 == pytest.approx(c.x_exponent)
        assert z2 == pytest.approx(c.z_exponent % 2)
        assert a2 == pytest.approx(c.axis_phase_exponent % 2)


# ---------------------------------------------------------------------------
# Clifford / stabilizer helpers
# ---------------------------------------------------------------------------


def test_clifford_params_table():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.5, 0.0) in params
    assert (1.0, 0.0, 0.25) in params
    # Cached: repeated calls return the same object.
    assert _clifford_as_phasedzx_params() is params


@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.0, 0.5),
        (0.5, 0.5, 0.0),
        (0.5, 0.5, 0.5),
        (0.5, 1.0, 0.0),
        (0.5, 1.5, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 0.0, 0.25),
        (1.0, 0.0, 0.5),
        (1.0, 0.0, 0.75),
        (1.0, 0.5, 0.0),
        (2.5, 0.5, 0.0),
        (0.5, 2.5, 0.0),
        (0.5, 0.5, 2.0),
    ],
)
def test_has_stabilizer_effect_true(x, z, a):
    g = _gate(x, z, a)
    assert g._has_stabilizer_effect_()
    assert cirq.has_stabilizer_effect(g)


@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.25, 0.0, 0.0),
        (0.5, 0.25, 0.0),
        (1.0, 0.0, 0.125),
        (0.5, 0.5, 0.25),
        (0.3, 0.5, 0.0),
        (0.5, 0.3, 0.0),
        (0.5, 0.5, 0.3),
    ],
)
def test_has_stabilizer_effect_false(x, z, a):
    g = _gate(x, z, a)
    assert not g._has_stabilizer_effect_()
    assert not cirq.has_stabilizer_effect(g)
    assert g.canonical_clifford() is None


def test_has_stabilizer_effect_parameterized_is_false():
    g = PhasedXZGate(
        x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.0
    )
    assert not g._has_stabilizer_effect_()
    assert g.canonical_clifford() is None


def test_has_stabilizer_effect_tolerance():
    assert _gate(0.5 + 1e-9, 0.5, 0.0)._has_stabilizer_effect_()
    assert not _gate(0.5 + 1e-7, 0.5, 0.0)._has_stabilizer_effect_()


def test_canonical_clifford_returns_self_when_already_canonical():
    g = _gate(0.5, 0.5, 0.0)
    assert g.canonical_clifford() is g


def test_canonical_clifford_rounds_small_errors():
    g = _gate(0.5 + 1e-10, 0.5, 0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c is not g
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == (0.5, 0.5, 0.0)


def test_canonical_clifford_canonicalizes_non_canonical_input():
    g = _gate(2.5, 0.5, 0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == pytest.approx(
        (0.5, 0.5, 0.0)
    )


# ---------------------------------------------------------------------------
# Equality, hashing, approx_eq
# ---------------------------------------------------------------------------


def test_equality_identical():
    assert _gate() == _gate()
    assert hash(_gate()) == hash(_gate())


def test_equality_periodic_in_exponents():
    g = _gate(0.5, 0.25, 0.125)
    assert g == _gate(2.5, 0.25, 0.125)
    assert g == _gate(0.5, 2.25, 0.125)
    assert g == _gate(0.5, 0.25, 2.125)
    assert hash(g) == hash(_gate(2.5, 2.25, 2.125))


def test_equality_not_equal_for_different_gates():
    g = _gate(0.5, 0.25, 0.125)
    assert g != _gate(0.5, 0.25, 1.125)
    assert g != _gate(0.5, 0.75, 0.125)
    assert g != _gate(0.25, 0.25, 0.125)


def test_equality_ignores_axis_phase_when_x_is_zero():
    a1 = _gate(0.0, 0.25, 0.1)
    a2 = _gate(0.0, 0.25, 0.7)
    assert a1 == a2
    np.testing.assert_allclose(cirq.unitary(a1), cirq.unitary(a2), atol=1e-12)


def test_equality_merges_axis_phase_and_z_when_x_is_one():
    b1 = _gate(1.0, 0.25, 0.125)
    b2 = _gate(1.0, 0.0, 0.25)
    assert b1 == b2
    assert cirq.equal_up_to_global_phase(cirq.unitary(b1), cirq.unitary(b2))


def test_equality_with_other_types():
    g = _gate()
    assert g != cirq.X
    assert g != 'PhXZ'
    assert g != None  # noqa: E711


def test_equality_parameterized():
    x = sympy.Symbol('x')
    g1 = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    g2 = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert g1 == g2
    assert hash(g1) == hash(g2)
    assert g1 != PhasedXZGate(
        x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.125
    )
    # Parameterized gates do NOT canonicalize before comparing.
    assert g1 != PhasedXZGate(
        x_exponent=x, z_exponent=0.25, axis_phase_exponent=2.125
    )
    assert g1 != PhasedXZGate(
        x_exponent=sympy.Symbol('y'), z_exponent=0.25, axis_phase_exponent=0.125
    )


def test_value_equality_values_uses_periodic_values():
    g = _gate()
    vals = g._value_equality_values_()
    assert vals == (
        cirq.PeriodicValue(0.5, 2),
        cirq.PeriodicValue(0.25, 2),
        cirq.PeriodicValue(0.125, 2),
    )


def test_value_equality_values_parameterized_raw():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert g._value_equality_values_() == (x, 0.25, 0.125)


def test_approx_eq():
    g = _gate()
    assert cirq.approx_eq(g, _gate())
    assert cirq.approx_eq(g, _gate(0.5 + 1e-12, 0.25, 0.125))
    assert not cirq.approx_eq(g, _gate(0.5 + 1e-3, 0.25, 0.125))
    assert cirq.approx_eq(g, _gate(0.5 + 1e-3, 0.25, 0.125), atol=1e-2)


# ---------------------------------------------------------------------------
# Parameterization
# ---------------------------------------------------------------------------


def test_is_parameterized_and_parameter_names():
    x, z, a = sympy.symbols('x z a')
    assert not cirq.is_parameterized(_gate())
    assert cirq.parameter_names(_gate()) == set()

    for gate, expected in [
        (PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125), {'x'}),
        (PhasedXZGate(x_exponent=0.5, z_exponent=z, axis_phase_exponent=0.125), {'z'}),
        (PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=a), {'a'}),
        (PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a), {'x', 'z', 'a'}),
    ]:
        assert cirq.is_parameterized(gate)
        assert cirq.parameter_names(gate) == expected


def test_parameter_names_combines_expressions():
    x, y, z = sympy.symbols('x y z')
    g = PhasedXZGate(
        x_exponent=x + y, z_exponent=z, axis_phase_exponent=0.125
    )
    assert cirq.parameter_names(g) == {'x', 'y', 'z'}


def test_resolve_parameters_basic():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    resolved = cirq.resolve_parameters(g, {'x': 0.5})
    assert resolved == _gate(0.5, 0.25, 0.125)
    assert not cirq.is_parameterized(resolved)


def test_resolve_parameters_converts_real_numbers_to_float():
    x, z, a = sympy.symbols('x z a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    r = cirq.resolve_parameters(g, {'x': 1, 'z': 2, 'a': 3})
    assert isinstance(r.x_exponent, float)
    assert isinstance(r.z_exponent, float)
    assert isinstance(r.axis_phase_exponent, float)
    assert (r.x_exponent, r.z_exponent, r.axis_phase_exponent) == (1.0, 2.0, 3.0)


def test_resolve_parameters_partial():
    x, z = sympy.symbols('x z')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=0.125)
    r = cirq.resolve_parameters(g, {'x': 0.5})
    assert cirq.is_parameterized(r)
    assert cirq.parameter_names(r) == {'z'}


def test_resolve_parameters_recursive():
    x, y = sympy.symbols('x y')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    non_recursive = cirq.resolve_parameters(g, {'x': 2 * y}, recursive=False)
    assert cirq.is_parameterized(non_recursive)
    recursive = cirq.resolve_parameters(g, {'x': 2 * y, 'y': 0.25}, recursive=True)
    assert not cirq.is_parameterized(recursive)
    assert recursive.x_exponent == pytest.approx(0.5)


@pytest.mark.parametrize('field', ['x', 'z', 'a'])
def test_resolve_parameters_rejects_complex(field):
    x, z, a = sympy.symbols('x z a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {field: 1 + 2j})


def test_resolve_parameters_rejects_sympy_imaginary():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'x': sympy.I})


def test_resolve_parameters_keeps_symbolic_result():
    x, y = sympy.symbols('x y')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    r = cirq.resolve_parameters(g, {'x': y})
    assert r.x_exponent == y
    assert cirq.is_parameterized(r)


# ---------------------------------------------------------------------------
# Power / inverse
# ---------------------------------------------------------------------------


def test_pow_one_returns_self():
    g = _gate()
    assert g**1 is g
    assert g**1.0 is g


def test_pow_minus_one_formula():
    g = _gate(0.5, 0.25, 0.125)
    inv = g**-1
    assert inv.x_exponent == -0.5
    assert inv.z_exponent == -0.25
    assert inv.axis_phase_exponent == pytest.approx(0.375)


def test_pow_minus_one_is_inverse():
    for x, z, a in [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (0.7, -0.3, 0.9)]:
        g = _gate(x, z, a)
        u = cirq.unitary(g)
        ui = cirq.unitary(g**-1)
        np.testing.assert_allclose(u @ ui, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(ui @ u, np.eye(2), atol=1e-12)


def test_pow_minus_one_involution():
    g = _gate(0.5, 0.25, 0.125)
    assert (g**-1) ** -1 == g


def test_pow_unsupported_exponents():
    g = _gate()
    for exp in [0, 2, -2, 0.5, 1.5]:
        with pytest.raises(TypeError):
            _ = g**exp


def test_pow_minus_one_parameterized():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    inv = g**-1
    assert inv.x_exponent == -x
    assert inv.z_exponent == -0.25
    assert inv.axis_phase_exponent == pytest.approx(0.375)


def test_cirq_inverse_protocol():
    g = _gate(0.5, 0.25, 0.125)
    inv = cirq.inverse(g)
    assert inv == g**-1
    np.testing.assert_allclose(
        cirq.unitary(inv) @ cirq.unitary(g), np.eye(2), atol=1e-12
    )


# ---------------------------------------------------------------------------
# with_z_exponent
# ---------------------------------------------------------------------------


def test_with_z_exponent():
    g = _gate(0.5, 0.25, 0.125)
    g2 = g.with_z_exponent(0.75)
    assert g2 == _gate(0.5, 0.75, 0.125)
    # Original is unchanged.
    assert g.z_exponent == 0.25


def test_with_z_exponent_symbolic():
    z = sympy.Symbol('z')
    g = _gate(0.5, 0.25, 0.125)
    g2 = g.with_z_exponent(z)
    assert g2.z_exponent is z
    assert g2.x_exponent == 0.5
    assert g2.axis_phase_exponent == 0.125


# ---------------------------------------------------------------------------
# phase_by
# ---------------------------------------------------------------------------


def test_phase_by_shifts_axis_phase():
    g = _gate(0.5, 0.25, 0.125)
    p = g._phase_by_(0.25, 0)
    assert p.axis_phase_exponent == pytest.approx(0.125 + 0.5)
    assert p.x_exponent == 0.5
    assert p.z_exponent == 0.25


def test_phase_by_matches_conjugation_by_z():
    g = _gate(0.5, 0.25, 0.125)
    turns = 0.25
    p = cirq.phase_by(g, turns, 0)
    z = np.diag([1.0, np.exp(1j * np.pi * 2 * turns)])
    expected = z @ cirq.unitary(g) @ z.conj().T
    np.testing.assert_allclose(cirq.unitary(p), expected, atol=1e-12)


def test_phase_by_wrong_qubit_index_asserts():
    g = _gate()
    with pytest.raises(AssertionError):
        g._phase_by_(0.25, 1)


# ---------------------------------------------------------------------------
# Pauli expansion
# ---------------------------------------------------------------------------


def test_pauli_expansion_matches_unitary():
    for x, z, a in [(0.5, 0.25, 0.125), (0.3, 0.2, 0.1), (1.0, 0.0, 0.0), (0.7, -0.3, 0.9)]:
        g = _gate(x, z, a)
        pe = g._pauli_expansion_()
        assert set(pe.keys()) <= {'I', 'X', 'Y', 'Z'}
        reconstructed = (
            pe.get('I', 0) * np.eye(2)
            + pe.get('X', 0) * cirq.unitary(cirq.X)
            + pe.get('Y', 0) * cirq.unitary(cirq.Y)
            + pe.get('Z', 0) * cirq.unitary(cirq.Z)
        )
        np.testing.assert_allclose(reconstructed, cirq.unitary(g), atol=1e-12)


def test_pauli_expansion_identity():
    pe = _gate(0.0, 0.0, 0.0)._pauli_expansion_()
    assert pe['I'] == pytest.approx(1)
    for k in 'XYZ':
        assert pe[k] == pytest.approx(0, abs=1e-12)


def test_pauli_expansion_parameterized_returns_not_implemented():
    g = PhasedXZGate(
        x_exponent=sympy.Symbol('x'), z_exponent=0.25, axis_phase_exponent=0.125
    )
    assert g._pauli_expansion_() is NotImplemented


# ---------------------------------------------------------------------------
# String / repr / diagram
# ---------------------------------------------------------------------------


def test_str():
    g = _gate(0.5, 0.25, 0.125)
    assert str(g) == 'PhXZ(a=0.125,x=0.5,z=0.25)'


def test_repr_roundtrip():
    g = _gate(0.5, 0.25, 0.125)
    assert repr(g) == (
        'cirq.PhasedXZGate(axis_phase_exponent=0.125, x_exponent=0.5, z_exponent=0.25)'
    )
    assert eval(repr(g)) == g


def test_repr_roundtrip_sympy():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert repr(g) == (
        "cirq.PhasedXZGate(axis_phase_exponent=0.125, x_exponent=sympy.Symbol('x'),"
        ' z_exponent=0.25)'
    )
    assert eval(repr(g)) == g


def test_circuit_diagram_info():
    g = _gate(0.5, 0.25, 0.125)
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols == ('PhXZ(a=0.125,x=0.5,z=0.25)',)


def test_circuit_diagram_info_with_precision():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    args = cirq.CircuitDiagramInfoArgs(
        known_qubits=[q],
        known_qubit_count=1,
        use_unicode_characters=True,
        precision=3,
        label_map=None,
    )
    info = cirq.circuit_diagram_info(g, args)
    assert info.wire_symbols == ('PhXZ(a=0.125,x=0.5,z=0.25)',)


def test_circuit_diagram():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    diagram = cirq.Circuit(g(q)).to_text_diagram()
    assert 'PhXZ(a=0.125,x=0.5,z=0.25)' in diagram


# ---------------------------------------------------------------------------
# JSON serialization
# ---------------------------------------------------------------------------


def test_json_dict():
    g = _gate(0.5, 0.25, 0.125)
    assert g._json_dict_() == {
        'axis_phase_exponent': 0.125,
        'x_exponent': 0.5,
        'z_exponent': 0.25,
    }


def test_json_roundtrip():
    g = _gate(0.5, 0.25, 0.125)
    restored = cirq.read_json(json_text=cirq.to_json(g))
    assert restored == g


def test_json_roundtrip_parameterized():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    restored = cirq.read_json(json_text=cirq.to_json(g))
    assert restored == g


# ---------------------------------------------------------------------------
# QASM
# ---------------------------------------------------------------------------


def test_qasm():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    qasm = cirq.qasm(cirq.Circuit(g(q)))
    assert 'u3(pi*0.5,pi*1.875,pi*0.375) q[0];' in qasm


def test_qasm_identity():
    q = cirq.LineQubit(0)
    g = _gate(0.0, 0.0, 0.0)
    qasm = cirq.qasm(cirq.Circuit(g(q)))
    assert 'u3(0,pi*1.5,pi*0.5) q[0];' in qasm


def test_qasm_direct_call():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    assert g._qasm_(args, (q,)) == 'u3(pi*0.5,pi*1.875,pi*0.375) q[0];\n'


def test_qasm_parameterized_raises():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(
        x_exponent=sympy.Symbol('x'), z_exponent=0.25, axis_phase_exponent=0.125
    )
    with pytest.raises(TypeError):
        cirq.qasm(cirq.Circuit(g(q)))


# ---------------------------------------------------------------------------
# Misc protocol conformance
# ---------------------------------------------------------------------------


def test_consistent_protocols():
    g = _gate(0.5, 0.25, 0.125)
    cirq.testing.assert_implements_consistent_protocols(g)


def test_consistent_protocols_clifford():
    g = _gate(0.5, 0.5, 0.0)
    cirq.testing.assert_implements_consistent_protocols(g)


def test_gate_operation_on_qubit():
    q = cirq.LineQubit(0)
    g = _gate()
    op = g.on(q)
    assert op.qubits == (q,)
    assert op.gate is g
    assert g.validate_args([q]) is None


def test_validate_args_wrong_qubit_count():
    g = _gate()
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        g.validate_args([cirq.LineQubit(0), cirq.LineQubit(1)])


def test_apply_unitary_through_circuit():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    sim = cirq.Simulator(seed=0)
    result = sim.simulate(cirq.Circuit(g(q)), initial_state=0)
    np.testing.assert_allclose(result.final_state_vector, cirq.unitary(g)[:, 0], atol=1e-6)


# ---------------------------------------------------------------------------
# Additional edge cases / refinement pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x,z,a,expected',
    [
        (1.0, 1.0, 0.0, (1.0, 0.0, 0.5)),
        (-1.0, 1.0, 0.0, (1.0, 0.0, -0.5)),
        (0.5, 0.5, 0.5, (0.5, 0.5, 0.5)),
        (0.5, 1.5, 0.0, (0.5, -0.5, 0.0)),
        (0.5, 1.0, 0.0, (0.5, 1.0, 0.0)),
        (0.5, 0.0, 1.0, (0.5, 0.0, 1.0)),
        (0.5, 0.0, -1.0, (0.5, 0.0, 1.0)),
        (0.5, 0.0, 3.0, (0.5, 0.0, 1.0)),
    ],
)
def test_canonical_boundaries(x, z, a, expected):
    c = _gate(x, z, a)._canonical()
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == pytest.approx(expected)


def test_canonical_sympy_axis_phase_zeroed_when_x_is_zero():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.25, axis_phase_exponent=a)
    c = g._canonical()
    assert c.x_exponent == 0.0
    assert c.z_exponent == 0.25
    assert c.axis_phase_exponent == 0


def test_canonical_sympy_axis_phase_shifted_when_x_is_one():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.25, axis_phase_exponent=a)
    c = g._canonical()
    assert c.x_exponent == 1.0
    assert c.z_exponent == 0
    assert sympy.simplify(c.axis_phase_exponent - (a + 0.125)) == 0


def test_canonical_sympy_x_and_a_untouched_with_z_zero():
    x, a = sympy.symbols('x a')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=a)
    c = g._canonical()
    assert c.x_exponent == x
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == a


def test_canonical_xza_mod_2_negative_z():
    x, z, a = _canonical_xza_mod_2(0.5, -0.25, 0.125)
    assert x == pytest.approx(0.5)
    assert z == pytest.approx(1.75)
    assert a == pytest.approx(0.125)


def test_all_clifford_params_have_stabilizer_effect():
    for x, z, a in _clifford_as_phasedzx_params():
        g = _gate(x, z, a)
        assert g._has_stabilizer_effect_(), (x, z, a)
        assert g.canonical_clifford() is not None, (x, z, a)


@pytest.mark.parametrize(
    'x,z,a',
    [(2.5, 0.5, 0.0), (0.5, 0.5, 2.0), (-0.5, 0.5, 0.0), (1.5, 0.0, 0.0), (1.0, 0.5, 0.0)],
)
def test_canonical_clifford_preserves_unitary(x, z, a):
    g = _gate(x, z, a)
    c = g.canonical_clifford()
    assert c is not None
    assert cirq.equal_up_to_global_phase(cirq.unitary(c), cirq.unitary(g))


def test_periodic_equality_preserves_unitary_exactly():
    g = _gate(0.5, 0.25, 0.125)
    u = cirq.unitary(g)
    for x, z, a in [(2.5, 0.25, 0.125), (0.5, 2.25, 0.125), (0.5, 0.25, 2.125)]:
        gg = _gate(x, z, a)
        assert gg == g
        np.testing.assert_allclose(cirq.unitary(gg), u, atol=1e-12)


def test_axis_phase_plus_one_negates_x_rotation():
    # Z^{a+1} X^x Z^{-(a+1)} == Z^a X^{-x} Z^{-a} up to global phase.
    g = _gate(0.5, 0.25, 0.125)
    g2 = _gate(0.5, 0.25, 1.125)
    assert g != g2
    flipped = _gate(-0.5, 0.25, 0.125)
    assert cirq.equal_up_to_global_phase(cirq.unitary(g2), cirq.unitary(flipped))
    assert not cirq.equal_up_to_global_phase(cirq.unitary(g), cirq.unitary(g2))
    # For a 180-degree X rotation (x=1), a+1 is only a global phase.
    h1 = _gate(1.0, 0.0, 0.0)
    h2 = _gate(1.0, 0.0, 1.0)
    assert cirq.equal_up_to_global_phase(cirq.unitary(h1), cirq.unitary(h2))


def test_with_z_exponent_is_z_phasing():
    g = _gate(0.5, 0.25, 0.125)
    g2 = g.with_z_exponent(0.75)
    expected = np.diag([1.0, np.exp(1j * np.pi * 0.5)]) @ cirq.unitary(g)
    np.testing.assert_allclose(cirq.unitary(g2), expected, atol=1e-12)


@pytest.mark.parametrize('x,z,a', [(0.3, 0.2, 0.1), (1.0, 0.0, 0.0), (0.0, 0.5, 0.0)])
def test_qasm_u3_formula_matches_unitary_up_to_global_phase(x, z, a):
    from cirq.circuits.qasm_output import QasmUGate

    g = _gate(x, z, a)
    ug = QasmUGate(lmda=0.5 - a, theta=x, phi=z + a - 0.5)
    assert cirq.equal_up_to_global_phase(cirq.unitary(ug), cirq.unitary(g))


def test_phase_by_negative_and_zero():
    g = _gate(0.5, 0.25, 0.125)
    assert g._phase_by_(-0.25, 0).axis_phase_exponent == pytest.approx(0.125 - 0.5)
    assert g._phase_by_(0.0, 0).axis_phase_exponent == pytest.approx(0.125)


def test_pow_dunder_returns_not_implemented():
    g = _gate()
    assert g.__pow__(2) is NotImplemented
    assert g.__pow__(0.5) is NotImplemented
    assert g.__pow__(1) is g
    assert isinstance(g.__pow__(-1), PhasedXZGate)


def test_full_decompose():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.125)
    ops = cirq.decompose(g.on(q))
    assert len(ops) == 3
    np.testing.assert_allclose(
        cirq.unitary(cirq.Circuit(ops)), cirq.unitary(g), atol=1e-12
    )


def test_is_parameterized_with_sympy_constants():
    # cirq treats any sympy.Basic (even numeric constants) as parameterized.
    assert cirq.is_parameterized(
        PhasedXZGate(x_exponent=sympy.Integer(1), z_exponent=0.25, axis_phase_exponent=0.125)
    )
    assert cirq.is_parameterized(
        PhasedXZGate(x_exponent=sympy.Float(0.5), z_exponent=0.25, axis_phase_exponent=0.125)
    )
    # ...and such a gate has no unitary.
    assert not cirq.has_unitary(
        PhasedXZGate(x_exponent=sympy.Integer(1), z_exponent=0.25, axis_phase_exponent=0.125)
    )


def test_resolve_parameters_on_non_parameterized_gate():
    g = _gate(0.5, 0.25, 0.125)
    assert cirq.resolve_parameters(g, {'x': 0.9}) == g


def test_approx_eq_parameterized():
    x = sympy.Symbol('x')
    p1 = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    p2 = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert cirq.approx_eq(p1, p2)
    assert not cirq.approx_eq(
        p1, PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.125)
    )


def test_json_roundtrip_sympy_rational():
    g = PhasedXZGate(
        x_exponent=sympy.Rational(1, 2), z_exponent=0.25, axis_phase_exponent=0.125
    )
    restored = cirq.read_json(json_text=cirq.to_json(g))
    assert restored == g


def test_str_and_diagram_parameterized():
    x = sympy.Symbol('x')
    p = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert str(p) == 'PhXZ(a=0.125,x=x,z=0.25)'
    assert cirq.circuit_diagram_info(p).wire_symbols == ('PhXZ(a=0.125,x=x,z=0.25)',)


def test_unitary_x_zero_is_diagonal():
    g = _gate(0.0, 0.3, 0.2)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.diag([1.0, np.exp(1j * np.pi * 0.3)]), atol=1e-12)


def test_unitary_x_two_is_identity_up_to_phase():
    g = _gate(2.0, 0.25, 0.125)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, _z_pow(0.25), atol=1e-12)


def test_decompose_ignores_extra_qubits():
    q0, q1 = cirq.LineQubit.range(2)
    g = _gate(0.5, 0.25, 0.125)
    ops = list(g._decompose_([q0, q1]))
    assert all(op.qubits == (q0,) for op in ops)


def test_pow_with_sympy_symbol_returns_not_implemented():
    g = _gate()
    assert g.__pow__(sympy.Symbol('t')) is NotImplemented


def test_pow_with_bool_true_returns_self():
    # True == 1 in Python, so the exponent==1 branch is taken.
    g = _gate()
    assert g.__pow__(True) is g


def test_from_zyz_angles_accepts_sympy_angles():
    a = sympy.Symbol('a')
    g = PhasedXZGate.from_zyz_angles(a, 0.2, 0.3)
    assert cirq.is_parameterized(g)
    assert cirq.parameter_names(g) == {'a'}
    assert g.x_exponent == pytest.approx(0.2 / np.pi)


def test_resolve_parameters_in_circuit():
    q = cirq.LineQubit(0)
    p = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.25, axis_phase_exponent=0.125)
    circuit = cirq.Circuit(p(q))
    assert cirq.is_parameterized(circuit)
    resolved = cirq.resolve_parameters(circuit, {'x': 0.5})
    assert not cirq.is_parameterized(resolved)
    np.testing.assert_allclose(
        cirq.unitary(resolved), cirq.unitary(_gate(0.5, 0.25, 0.125)), atol=1e-12
    )


def test_value_equality_values_merge_x_one_and_z():
    b1 = _gate(1.0, 0.25, 0.125)
    b2 = _gate(1.0, 0.0, 0.25)
    assert b1._value_equality_values_() == b2._value_equality_values_()


def test_gate_operation_unitary_matches_gate():
    q = cirq.LineQubit(0)
    g = _gate()
    op = g.on(q)
    assert cirq.has_unitary(op)
    np.testing.assert_allclose(cirq.unitary(op), cirq.unitary(g), atol=1e-12)


@pytest.mark.parametrize('x', [0.5, 2.5, -3.5])
def test_unitary_half_integer_x_period_four(x):
    """x % 1 == 0.5 branch uses (-1)**floor(x), so the unitary is periodic mod 4."""
    u = cirq.unitary(_gate(x, 0.0, 0.0))
    expected = cirq.unitary(_gate(0.5, 0.0, 0.0))
    np.testing.assert_allclose(u, expected, atol=1e-15)


@pytest.mark.parametrize('x', [1.5, 3.5, -0.5])
def test_unitary_half_integer_x_odd_quarter_turns(x):
    u = cirq.unitary(_gate(x, 0.0, 0.0))
    expected = cirq.unitary(_gate(-0.5, 0.0, 0.0))
    np.testing.assert_allclose(u, expected, atol=1e-15)


def test_has_stabilizer_effect_rounding_but_not_clifford():
    # Rounds cleanly to 2 decimals but is not a Clifford.
    g = _gate(0.33, 0.0, 0.0)
    assert not g._has_stabilizer_effect_()
    assert g.canonical_clifford() is None


def test_has_stabilizer_effect_z_tolerance():
    assert _gate(0.5, 0.5 + 1e-9, 0.0)._has_stabilizer_effect_()
    assert not _gate(0.5, 0.5 + 1e-7, 0.0)._has_stabilizer_effect_()


def test_has_stabilizer_effect_a_tolerance():
    assert _gate(0.5, 0.5, 1e-9)._has_stabilizer_effect_()
    assert not _gate(0.5, 0.5, 1e-7)._has_stabilizer_effect_()


def test_canonical_xza_mod_2_x_greater_than_one():
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(1.0)


def test_canonical_xza_mod_2_x_negative():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)


def test_canonical_xza_mod_2_x_zero_resets_axis_phase():
    x, z, a = _canonical_xza_mod_2(2.0, 0.25, 0.75)
    assert x == pytest.approx(0.0)
    assert z == pytest.approx(0.25)
    assert a == pytest.approx(0.0)


def test_canonical_xza_mod_2_x_one_absorbs_z():
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == pytest.approx(1.0)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(0.25)


def test_canonical_xza_mod_2_x_one_with_zero_z_keeps_axis_phase():
    x, z, a = _canonical_xza_mod_2(1.0, 0.0, 0.25)
    assert (x, z, a) == pytest.approx((1.0, 0.0, 0.25))


def test_phased_xz_gate_is_exported_in_cirq_ops():
    assert cirq.ops.PhasedXZGate is PhasedXZGate
    assert issubclass(PhasedXZGate, cirq.Gate)
