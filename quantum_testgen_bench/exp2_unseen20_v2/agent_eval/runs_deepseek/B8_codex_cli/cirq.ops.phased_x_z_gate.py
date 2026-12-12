"""Deterministic, self-contained pytest suite for cirq.ops.phased_x_z_gate.

Only imports the real installed ``cirq.ops.phased_x_z_gate`` module (never the
read-only reference copy shipped alongside these tests).
"""

import numpy as np
import pytest
import sympy

import cirq
from cirq.ops import phased_x_z_gate as pxz


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make(x=0.0, z=0.0, a=0.0):
    return cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)


def expected_unitary(x, z, a):
    """Independent implementation of the documented closed-form matrix."""
    x = float(x)
    z = float(z)
    a = float(a)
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


PAULIS = {
    'I': np.eye(2, dtype=complex),
    'X': np.array([[0, 1], [1, 0]], dtype=complex),
    'Y': np.array([[0, -1j], [1j, 0]], dtype=complex),
    'Z': np.array([[1, 0], [0, -1]], dtype=complex),
}


# ---------------------------------------------------------------------------
# Construction and properties
# ---------------------------------------------------------------------------
def test_construction_and_properties():
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.1
    assert isinstance(g, cirq.Gate)
    assert isinstance(g, cirq.PhasedXZGate)
    # The module under test exposes the same class object.
    assert pxz.PhasedXZGate is cirq.PhasedXZGate


def test_construction_is_keyword_only():
    with pytest.raises(TypeError):
        cirq.PhasedXZGate(0.5, 0.25, 0.1)  # positional args not allowed


def test_properties_are_read_only():
    g = make(0.5, 0.25, 0.1)
    with pytest.raises(AttributeError):
        g.x_exponent = 0.2


def test_num_qubits():
    g = make(0.5, 0.25, 0.1)
    assert g._num_qubits_() == 1
    assert cirq.num_qubits(g) == 1


# ---------------------------------------------------------------------------
# Equality / hashing (periodic canonicalization)
# ---------------------------------------------------------------------------
def test_periodic_equality():
    assert make(0.5, 0.5, 0.5) == make(0.5, 0.5, 0.5)
    # Values are compared modulo 2.
    assert make(0.5, 0.5, 0.5) == make(0.5, 2.5, 0.5)
    assert make(0.5, 0.0, 0.0) == make(0.5, 0.0, 2.0)
    # -x with shifted axis phase is the same gate as x with axis phase + 1.
    assert make(-0.5, 0.0, 0.0) == make(0.5, 0.0, 1.0)
    assert make(1.5, 0.0, 0.0) == make(0.5, 0.0, 1.0)


def test_x_zero_makes_axis_phase_irrelevant():
    assert make(0.0, 0.25, 0.3) == make(0.0, 0.25, 1.7)
    assert make(0.0, 0.25, 0.0) == make(0.0, 0.25, 2.0)


def test_inequality_and_hash():
    a = make(0.5, 0.5, 0.5)
    b = make(0.5, 0.5, 0.4)
    assert a != b
    assert a != cirq.X
    # Equal gates must hash equal.
    assert hash(make(0.5, 0.5, 0.5)) == hash(make(0.5, 2.5, 0.5))
    assert hash(a) == hash(make(0.5, 0.5, 0.5))


def test_approximate_equality():
    assert cirq.approx_eq(make(0.5, 0.5, 0.5), make(0.5 + 1e-9, 0.5, 0.5), atol=1e-6)
    assert not cirq.approx_eq(make(0.5, 0.5, 0.5), make(0.5 + 1e-3, 0.5, 0.5), atol=1e-6)


def test_value_equality_values_parameterized_vs_not():
    s = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=s, axis_phase_exponent=s)
    assert gp._value_equality_values_() == (s, s, s)

    g = make(0.5, 0.5, 0.5)
    vals = g._value_equality_values_()
    assert len(vals) == 3
    assert all(isinstance(v, cirq.PeriodicValue) for v in vals)


# ---------------------------------------------------------------------------
# Unitary
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "x,z,a",
    [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (0.3, 0.7, -0.4),
        (1.25, 0.5, 0.75),
        (1.5, 0.25, 0.1),
        (-0.5, 0.3, 0.9),
    ],
)
def test_unitary_matches_documented_formula(x, z, a):
    g = make(x, z, a)
    np.testing.assert_allclose(cirq.unitary(g), expected_unitary(x, z, a), atol=1e-12)


def test_unitary_identity_and_x():
    np.testing.assert_allclose(cirq.unitary(make(0.0, 0.0, 0.0)), np.eye(2), atol=1e-12)
    np.testing.assert_allclose(
        cirq.unitary(make(1.0, 0.0, 0.0)), PAULIS['X'], atol=1e-12
    )


def test_unitary_half_integer_exponents_are_exact():
    # Half-integer exponents hit the special-cased branch that avoids round-off.
    np.testing.assert_allclose(
        cirq.unitary(make(0.5, 0.0, 0.0)),
        np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]]),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        cirq.unitary(make(1.5, 0.0, 0.0)),
        np.array([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]]),
        atol=1e-12,
    )


def test_unitary_is_unitary_matrix():
    g = make(0.37, 0.62, -0.21)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-12)


def test_has_unitary_flag():
    assert cirq.has_unitary(make(0.5, 0.5, 0.5))
    assert make(0.5, 0.5, 0.5)._has_unitary_() is True
    gp = cirq.PhasedXZGate(
        x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0
    )
    assert gp._has_unitary_() is False
    assert not cirq.has_unitary(gp)
    assert gp._unitary_() is None


# ---------------------------------------------------------------------------
# from_zyz / from_matrix
# ---------------------------------------------------------------------------
def test_from_zyz_exponents_matches_rz_ry_rz():
    z0, y, z1 = 0.3, 0.8, -0.2
    g = cirq.PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(
        cirq.Z(q) ** z0, cirq.Y(q) ** y, cirq.Z(q) ** z1
    )
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(circuit), atol=1e-10)
    # Explicit closed form of the returned parameters.
    assert g == cirq.PhasedXZGate(
        axis_phase_exponent=-z0 + 0.5, x_exponent=y, z_exponent=z0 + z1
    )


def test_from_zyz_angles_matches_exponents_and_radians():
    z0_rad, y_rad, z1_rad = 0.9, 2.1, -1.2
    g_ang = cirq.PhasedXZGate.from_zyz_angles(z0_rad, y_rad, z1_rad)
    g_exp = cirq.PhasedXZGate.from_zyz_exponents(
        z0=z0_rad / np.pi, y=y_rad / np.pi, z1=z1_rad / np.pi
    )
    assert g_ang == g_exp

    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(
        cirq.rz(z0_rad)(q), cirq.ry(y_rad)(q), cirq.rz(z1_rad)(q)
    )
    assert cirq.allclose_up_to_global_phase(
        cirq.unitary(g_ang), cirq.unitary(circuit), atol=1e-10
    )


def test_from_matrix_roundtrip():
    for x, z, a in [(0.5, 0.5, 0.5), (1.0, 0.0, 0.0), (0.3, 0.7, -0.4)]:
        g = make(x, z, a)
        recovered = cirq.PhasedXZGate.from_matrix(cirq.unitary(g))
        assert cirq.approx_eq(recovered, g, atol=1e-9)


def test_from_matrix_known_operators():
    q = cirq.LineQubit(0)
    for gate in [cirq.H, cirq.X ** 0.5, cirq.Y ** 0.25, cirq.Z ** 0.5]:
        mat = cirq.unitary(gate)
        recovered = cirq.PhasedXZGate.from_matrix(mat)
        assert cirq.allclose_up_to_global_phase(
            cirq.unitary(recovered), mat, atol=1e-9
        )


def test_from_matrix_returns_canonical():
    g = make(0.5, 0.5, 0.5)
    recovered = cirq.PhasedXZGate.from_matrix(cirq.unitary(g))
    assert recovered == recovered._canonical()


# ---------------------------------------------------------------------------
# with_z_exponent / pow / phase_by
# ---------------------------------------------------------------------------
def test_with_z_exponent():
    g = make(0.4, 0.1, 0.2)
    g2 = g.with_z_exponent(0.9)
    assert g2.z_exponent == 0.9
    assert g2.x_exponent == 0.4
    assert g2.axis_phase_exponent == 0.2
    # Original untouched.
    assert g.z_exponent == 0.1


def test_pow_one_returns_self():
    g = make(0.4, 0.1, 0.2)
    assert (g ** 1) is g


def test_pow_minus_one_is_inverse():
    g = make(0.4, 0.1, 0.2)
    inv = g ** -1
    assert isinstance(inv, cirq.PhasedXZGate)
    assert inv.x_exponent == -0.4
    assert inv.z_exponent == -0.1
    assert inv.axis_phase_exponent == 0.2 + 0.1
    np.testing.assert_allclose(
        cirq.unitary(inv), cirq.unitary(g).conj().T, atol=1e-10
    )


def test_pow_unsupported_exponent():
    g = make(0.4, 0.1, 0.2)
    assert g.__pow__(2) is NotImplemented
    with pytest.raises(TypeError):
        g ** 2


def test_phase_by():
    g = make(0.4, 0.1, 0.2)
    phased = g._phase_by_(0.25, 0)
    assert phased == make(0.4, 0.1, 0.2 + 0.25 * 2)
    assert phased.axis_phase_exponent == pytest.approx(0.7)


def test_phase_by_wrong_qubit_asserts():
    g = make(0.4, 0.1, 0.2)
    with pytest.raises(AssertionError):
        g._phase_by_(0.25, 1)


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------
def test_decompose_structure():
    g = make(0.4, 0.1, 0.2)
    q = cirq.LineQubit(0)
    ops_list = list(g._decompose_([q]))
    assert len(ops_list) == 3
    z_minus_a, x_op, z_op = ops_list
    assert z_minus_a == cirq.Z(q) ** -0.2
    assert x_op == cirq.X(q) ** 0.4
    assert z_op == cirq.Z(q) ** (0.2 + 0.1)


def test_decompose_matches_unitary():
    g = make(0.4, 0.1, 0.2)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g._decompose_([q]))
    np.testing.assert_allclose(
        cirq.unitary(circuit), cirq.unitary(g), atol=1e-10
    )


# ---------------------------------------------------------------------------
# Parameterization
# ---------------------------------------------------------------------------
def test_is_parameterized_and_names():
    s = sympy.Symbol('s')
    t = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=t, axis_phase_exponent=0.0)
    assert gp._is_parameterized_() is True
    assert cirq.is_parameterized(gp)
    assert gp._parameter_names_() == {'s', 't'}
    assert not cirq.is_parameterized(make(0.5, 0.5, 0.5))


def test_resolve_parameters():
    s = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=s, axis_phase_exponent=0.0)
    resolved = gp._resolve_parameters_(cirq.ParamResolver({'t': 0.3}), False)
    assert resolved == make(0.3, 0.3, 0.0)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)


def test_resolve_parameters_converts_real_to_float():
    s = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    resolved = gp._resolve_parameters_(cirq.ParamResolver({'t': 2}), False)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 2.0


def test_resolve_parameters_rejects_complex():
    s = sympy.Symbol('t')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    with pytest.raises(ValueError, match='Complex exponent'):
        gp._resolve_parameters_(cirq.ParamResolver({'t': 1 + 2j}), False)


def test_resolve_parameters_partial_stays_parameterized():
    s = sympy.Symbol('t')
    u = sympy.Symbol('u')
    gp = cirq.PhasedXZGate(x_exponent=s, z_exponent=u, axis_phase_exponent=0.0)
    resolved = gp._resolve_parameters_(cirq.ParamResolver({'t': 0.3}), False)
    assert resolved.x_exponent == 0.3
    assert resolved.z_exponent == u
    assert cirq.is_parameterized(resolved)


# ---------------------------------------------------------------------------
# Stabilizer / Clifford
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "x,z,a",
    [
        (0.0, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (1.0, 0.0, 0.0),
        (1.0, 0.0, 0.25),
        (0.0, 0.5, 0.0),
    ],
)
def test_has_stabilizer_effect_cliffords(x, z, a):
    g = make(x, z, a)
    assert g._has_stabilizer_effect_() is True
    assert g.canonical_clifford() is not None


@pytest.mark.parametrize("x,z,a", [(0.3, 0.0, 0.0), (0.5, 0.25, 0.5), (0.25, 0.0, 0.0)])
def test_has_stabilizer_effect_non_cliffords(x, z, a):
    g = make(x, z, a)
    assert g._has_stabilizer_effect_() is False
    assert g.canonical_clifford() is None


def test_has_stabilizer_effect_false_when_parameterized():
    gp = cirq.PhasedXZGate(
        x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0
    )
    assert gp._has_stabilizer_effect_() is False


def test_canonical_clifford_returns_self_when_canonical():
    g = make(0.5, 0.5, 0.5)
    assert g.canonical_clifford() is g


def test_canonical_clifford_rounds_small_errors():
    g = make(0.5 + 1e-9, 0.5, 0.5)
    assert g._has_stabilizer_effect_() is True
    c = g.canonical_clifford()
    assert c is not g
    assert c == make(0.5, 0.5, 0.5)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "inp,out",
    [
        ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ((1.0, 0.5, 0.0), (1.0, 0.0, 0.25)),
        ((-0.5, 0.3, 0.1), (0.5, 0.3, 1.1)),
        ((0.0, 5.0, 7.0), (0.0, 1.0, 0.0)),
        ((1.5, 0.0, 0.0), (0.5, 0.0, 1.0)),
        ((3.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    ],
)
def test_canonical_xza_mod_2(inp, out):
    assert pxz._canonical_xza_mod_2(*inp) == pytest.approx(out)


def test_clifford_params_frozenset_and_cache():
    params = pxz._clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28
    # Cached: identical object returned on subsequent calls.
    assert pxz._clifford_as_phasedzx_params() is params
    assert (0.5, 0.5, 0.5) in params
    assert (0.3, 0.3, 0.3) not in params


# ---------------------------------------------------------------------------
# Repr / str / diagram / json / qasm
# ---------------------------------------------------------------------------
def test_repr_is_eval_roundtrippable():
    g = make(0.5, 0.25, 0.1)
    text = repr(g)
    assert text == (
        'cirq.PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.5, z_exponent=0.25)'
    )
    assert eval(text, {'cirq': cirq}) == g


def test_repr_with_symbols():
    t = sympy.Symbol('t')
    g = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert eval(repr(g), {'cirq': cirq, 'sympy': sympy, 't': t}) == g


def test_str_matches_diagram_symbol():
    g = make(0.5, 0.25, 0.1)
    assert str(g) == cirq.circuit_diagram_info(g).wire_symbols[0]
    assert str(g) == 'PhXZ(a=0.1,x=0.5,z=0.25)'


def test_circuit_diagram_info():
    g = make(0.5, 0.25, 0.1)
    info = g._circuit_diagram_info_(cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT)
    assert info == 'PhXZ(a=0.1,x=0.5,z=0.25)'


def test_json_dict_keys_and_roundtrip():
    g = make(0.5, 0.25, 0.1)
    d = g._json_dict_()
    assert set(d) == {'axis_phase_exponent', 'x_exponent', 'z_exponent'}
    assert d['x_exponent'] == 0.5
    text = cirq.to_json(g)
    assert cirq.read_json(json_text=text) == g


def test_qasm():
    g = make(0.5, 0.25, 0.1)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(qubit_id_map={q: 'q0'})
    out = g._qasm_(args, (q,))
    assert isinstance(out, str)
    assert out.startswith('u3(')
    assert 'q0' in out


# ---------------------------------------------------------------------------
# Pauli expansion
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("x,z,a", [(0.5, 0.0, 0.0), (0.3, 0.7, -0.4), (1.0, 0.0, 0.0)])
def test_pauli_expansion_reconstructs_unitary(x, z, a):
    g = make(x, z, a)
    pe = g._pauli_expansion_()
    # LinearDict omits (near-)zero coefficients, so keys are a subset.
    assert set(pe.keys()) <= {'I', 'X', 'Y', 'Z'}
    mat = sum(pe[k] * PAULIS[k] for k in pe.keys())
    np.testing.assert_allclose(mat, cirq.unitary(g), atol=1e-12)


def test_pauli_expansion_not_implemented_when_parameterized():
    gp = cirq.PhasedXZGate(
        x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0
    )
    assert gp._pauli_expansion_() is NotImplemented


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------
def test_canonical_ranges():
    c = make(0.3, 0.7, 0.9)._canonical()
    assert 0.0 <= c.x_exponent <= 1.0
    assert -1.0 < c.z_exponent <= 1.0
    assert -1.0 < c.axis_phase_exponent <= 1.0
    # Negative x is reflected.
    c2 = make(-0.3, 0.0, 0.0)._canonical()
    assert c2.x_exponent == pytest.approx(0.3)
    # Unitaries are preserved up to global phase under canonicalization.
    g = make(2.5, 3.1, -4.2)
    assert cirq.allclose_up_to_global_phase(
        cirq.unitary(g), cirq.unitary(g._canonical()), atol=1e-9
    )


# ---------------------------------------------------------------------------
# Additional edge-case / invariant coverage
# ---------------------------------------------------------------------------
def test_canonical_skips_sympy_but_canonicalizes_numbers():
    s = sympy.Symbol('t')
    g = cirq.PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.1)
    c = g._canonical()
    assert c.x_exponent == s
    assert c.z_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(0.1)


def test_canonical_is_idempotent():
    for x, z, a in [(0.3, 0.7, 0.9), (2.5, 3.1, -4.2), (-0.3, 0.0, 0.0)]:
        c = make(x, z, a)._canonical()
        assert c._canonical() == c


@pytest.mark.parametrize("field", ["x_exponent", "z_exponent", "axis_phase_exponent"])
def test_resolve_parameters_rejects_complex_all_fields(field):
    s = sympy.Symbol('t')
    kwargs = dict(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    kwargs[field] = s
    g = cirq.PhasedXZGate(**kwargs)
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(cirq.ParamResolver({'t': 1 + 2j}), False)


def test_double_inverse_is_approximately_identity_map():
    g = make(0.4, 0.1, 0.2)
    back = (g ** -1) ** -1
    assert cirq.approx_eq(back, g, atol=1e-9)
    # Exact float arithmetic keeps the unitary equal within tolerance.
    np.testing.assert_allclose(cirq.unitary(back), cirq.unitary(g), atol=1e-12)


def test_pow_protocol_matches_operator():
    g = make(0.4, 0.1, 0.2)
    assert cirq.pow(g, -1) == g ** -1
    assert cirq.pow(g, 1) == g


def test_canonical_clifford_for_noncanonical_input():
    # x==1, z!=0 collapses z into the axis phase.
    g = make(1.0, 0.5, 0.0)
    assert g._has_stabilizer_effect_() is True
    c = g.canonical_clifford()
    assert c == make(1.0, 0.0, 0.25)
    assert pxz._canonical_xza_mod_2(1.0, 0.0, 0.25) in pxz._clifford_as_phasedzx_params()


def test_stabilizer_tolerance_boundary():
    # Within 1e-8 of a grid value -> Clifford.
    assert make(0.5 + 1e-9, 0.5, 0.5)._has_stabilizer_effect_() is True
    # Outside the tolerance -> not a Clifford.
    assert make(0.5 + 1e-6, 0.5, 0.5)._has_stabilizer_effect_() is False
    assert make(0.5 + 1e-6, 0.5, 0.5).canonical_clifford() is None


def test_negative_half_integer_exactness():
    # x=-0.5 exercises the half-integer branch with a negative floor.
    np.testing.assert_allclose(
        cirq.unitary(make(-0.5, 0.0, 0.0)),
        np.array([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]]),
        atol=1e-12,
    )


def test_identity_string():
    assert str(make(0.0, 0.0, 0.0)) == 'PhXZ(a=0,x=0,z=0)'


def test_decompose_gate_types():
    g = make(0.4, 0.1, 0.2)
    q = cirq.LineQubit(0)
    z0, x1, z2 = list(g._decompose_([q]))
    assert isinstance(z0.gate, cirq.ZPowGate)
    assert isinstance(x1.gate, cirq.XPowGate)
    assert isinstance(z2.gate, cirq.ZPowGate)


def test_gate_usable_in_circuit_and_unitary_consistent():
    g = make(0.37, 0.62, -0.21)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g(q))
    np.testing.assert_allclose(cirq.unitary(circuit), cirq.unitary(g), atol=1e-12)
    # Circuit diagram contains the wire symbol.
    assert 'PhXZ(' in str(circuit)


def test_zyz_roundtrip_for_many_fixed_gates():
    for x, z, a in [(0.5, 0.5, 0.5), (0.3, 0.7, -0.4), (1.25, 0.5, 0.75)]:
        g = make(x, z, a)
        u = cirq.unitary(g)
        recovered = cirq.PhasedXZGate.from_matrix(u)
        z0, y, z1 = cirq.deconstruct_single_qubit_matrix_into_angles(u)
        g2 = cirq.PhasedXZGate.from_zyz_angles(z0, y, z1)
        assert cirq.allclose_up_to_global_phase(
            cirq.unitary(g2), cirq.unitary(recovered), atol=1e-9
        )


def test_json_roundtrip_with_symbol():
    t = sympy.Symbol('t')
    g = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    back = cirq.read_json(json_text=cirq.to_json(g))
    assert back == g


def test_qasm_consistent_with_circuit_qasm():
    g = make(0.5, 0.25, 0.1)
    q = cirq.LineQubit(0)
    direct = g._qasm_(cirq.QasmArgs(qubit_id_map={q: 'q0'}), (q,))
    circuit_qasm = cirq.qasm(cirq.Circuit(g(q)))
    u3_direct = direct.split(' ')[0]
    assert u3_direct in circuit_qasm


def test_pauli_expansion_protocol():
    g = make(0.3, 0.7, -0.4)
    pe = cirq.pauli_expansion(g)
    assert set(pe.keys()) <= {'I', 'X', 'Y', 'Z'}
    mat = sum(pe[k] * PAULIS[k] for k in pe.keys())
    np.testing.assert_allclose(mat, cirq.unitary(g), atol=1e-12)


def test_full_turn_x_zeroes_axis_phase():
    # x % 2 == 0 resets the (otherwise irrelevant) axis phase to 0.
    assert make(2.0, 0.5, 0.3) == make(0.0, 0.5, 0.0)
    assert make(-2.0, 0.5, 0.3) == make(0.0, 0.5, 0.0)


def test_hashable_in_collections():
    gates = {make(0.5, 0.5, 0.5), make(0.5, 0.5, 0.5), make(0.3, 0.0, 0.0)}
    assert len(gates) == 2
    d = {make(0.5, 0.5, 0.5): 'a'}
    assert d[make(0.5, 2.5, 0.5)] == 'a'


def test_equality_reflexive_and_unrelated():
    g = make(0.5, 0.5, 0.5)
    assert g == g
    assert not (g != g)
    assert g != object()
    assert g != 'not a gate'
