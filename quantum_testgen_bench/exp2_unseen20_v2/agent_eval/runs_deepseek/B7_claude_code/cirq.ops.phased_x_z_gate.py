# Copyright 2022 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic unit tests for cirq.ops.phased_x_z_gate."""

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
from cirq.testing import assert_allclose_up_to_global_phase, random_special_unitary

Q = cirq.LineQubit(0)


def _gate(x=0.5, z=0.25, a=0.1):
    return PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)


# ---------------------------------------------------------------------------
# Construction, properties, and basic shape
# ---------------------------------------------------------------------------


def test_constructor_and_properties():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.1


def test_constructor_is_keyword_only():
    with pytest.raises(TypeError):
        PhasedXZGate(0.5, 0.25, 0.1)


def test_is_gate_and_num_qubits():
    g = _gate()
    assert isinstance(g, cirq.Gate)
    assert cirq.num_qubits(g) == 1
    assert g.num_qubits() == 1


def test_symbols_accepted():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=t / 2, axis_phase_exponent=0)
    assert g.x_exponent is t
    assert g.z_exponent == t / 2


# ---------------------------------------------------------------------------
# Unitary correctness
# ---------------------------------------------------------------------------


def test_unitary_matches_closed_form():
    g = _gate(x=0.3, z=0.4, a=0.2)
    x, z, a = 0.3, 0.4, 0.2
    cpxh = 1j**x
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    expected = np.array(
        [[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]]
    )
    assert_allclose_up_to_global_phase(cirq.unitary(g), expected, atol=1e-12, rtol=0)


def test_unitary_is_unitary():
    rng = np.random.RandomState(1234)
    for _ in range(10):
        g = PhasedXZGate(
            x_exponent=rng.uniform(-2, 2),
            z_exponent=rng.uniform(-2, 2),
            axis_phase_exponent=rng.uniform(-2, 2),
        )
        np.testing.assert_allclose(cirq.unitary(g) @ cirq.unitary(g).conj().T, np.eye(2), atol=1e-12)


@pytest.mark.parametrize('x', [0.5, 1.5, -0.5, -1.5, 2.5])
def test_half_integer_unitary_is_exact(x):
    g = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    # ucx = 0.5 + 0.5j * (-1)**floor(x) => magnitude 1/sqrt(2) entries exactly
    expected = 0.5 + 0.5j * (-1) ** math.floor(x)
    np.testing.assert_allclose(u[0, 0], expected, atol=0)
    np.testing.assert_allclose(u[1, 1], expected, atol=0)
    np.testing.assert_allclose(u[0, 1], expected.conjugate(), atol=0)


def test_identity_gate():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    np.testing.assert_allclose(cirq.unitary(g), np.eye(2), atol=1e-12)


def test_unitary_parameterized_is_none():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0, axis_phase_exponent=0)
    assert cirq.unitary(g, default=None) is None


# ---------------------------------------------------------------------------
# has_unitary / is_parameterized
# ---------------------------------------------------------------------------


def test_has_unitary():
    assert cirq.has_unitary(_gate())
    assert not cirq.has_unitary(
        PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0, axis_phase_exponent=0)
    )


def test_is_parameterized():
    t = sympy.Symbol('t')
    assert not cirq.is_parameterized(_gate())
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=t, z_exponent=0, axis_phase_exponent=0))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=0, z_exponent=t, axis_phase_exponent=0))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=0, z_exponent=0, axis_phase_exponent=t))


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------


def test_canonical_negative_x_flips_axis():
    g = PhasedXZGate(x_exponent=-0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    c = g._canonical()
    assert c.x_exponent == 0.5
    assert c.axis_phase_exponent == pytest.approx(-0.9)


def test_canonical_zero_x_zeroes_axis():
    g = PhasedXZGate(x_exponent=2.0, z_exponent=0.3, axis_phase_exponent=0.9)
    c = g._canonical()
    assert c.x_exponent == 0.0
    assert c.axis_phase_exponent == 0.0


def test_canonical_x_above_one():
    g = PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(1.0)


def test_canonical_180_x_absorbs_z():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=1.0, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == 1.0
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == pytest.approx(0.5)


def test_canonical_preserves_unitary():
    rng = np.random.RandomState(7)
    for _ in range(20):
        g = PhasedXZGate(
            x_exponent=rng.uniform(-4, 4),
            z_exponent=rng.uniform(-4, 4),
            axis_phase_exponent=rng.uniform(-4, 4),
        )
        c = g._canonical()
        assert_allclose_up_to_global_phase(cirq.unitary(c), cirq.unitary(g), atol=1e-10)


def test_canonical_ranges():
    rng = np.random.RandomState(99)
    for _ in range(50):
        g = PhasedXZGate(
            x_exponent=rng.uniform(-4, 4),
            z_exponent=rng.uniform(-4, 4),
            axis_phase_exponent=rng.uniform(-4, 4),
        )
        c = g._canonical()
        assert 0 <= c.x_exponent <= 1
        assert -1 < c.z_exponent <= 1
        assert -1 < c.axis_phase_exponent <= 1


def test_canonical_sympy_not_modified():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=t, axis_phase_exponent=t)
    c = g._canonical()
    assert c.x_exponent is t
    assert c.z_exponent is t
    assert c.axis_phase_exponent is t


def test_canonical_xza_mod_2_matches_canonical():
    rng = np.random.RandomState(5)
    for _ in range(50):
        x = rng.uniform(-4, 4)
        z = rng.uniform(-4, 4)
        a = rng.uniform(-4, 4)
        cx, cz, ca = _canonical_xza_mod_2(x, z, a)
        direct = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)._canonical()
        assert cx == pytest.approx(direct.x_exponent)
        # mod-2 equivalent for z and a
        assert (cz - direct.z_exponent) % 2 == pytest.approx(0.0)
        assert (ca - direct.axis_phase_exponent) % 2 == pytest.approx(0.0)


def test_canonical_xza_mod_2_zero_x():
    assert _canonical_xza_mod_2(0.0, 0.7, 0.3) == (0.0, 0.7, 0.0)


# ---------------------------------------------------------------------------
# Equality and hashing
# ---------------------------------------------------------------------------


def test_value_equality_periodic():
    a = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.25)
    b = PhasedXZGate(x_exponent=2.5, z_exponent=2.25, axis_phase_exponent=-1.75)
    assert (2.5 % 2) == 0.5
    assert a == b
    assert hash(a) == hash(b)


def test_value_inequality():
    a = _gate()
    assert a != _gate(x=0.4)
    assert a != _gate(z=0.9)
    assert a != _gate(a=0.9)
    assert a != object()


def test_value_equality_parameterized():
    t = sympy.Symbol('t')
    a = PhasedXZGate(x_exponent=t, z_exponent=0, axis_phase_exponent=0)
    b = PhasedXZGate(x_exponent=t, z_exponent=0, axis_phase_exponent=0)
    c = PhasedXZGate(x_exponent=t + 2, z_exponent=0, axis_phase_exponent=0)
    assert a == b
    assert a != c


# ---------------------------------------------------------------------------
# from_zyz_angles / from_zyz_exponents
# ---------------------------------------------------------------------------


def test_zyz_exponents_formula():
    g = PhasedXZGate.from_zyz_exponents(z0=0.2, y=0.3, z1=0.4)
    assert g.axis_phase_exponent == pytest.approx(-0.2 + 0.5)
    assert g.x_exponent == pytest.approx(0.3)
    assert g.z_exponent == pytest.approx(0.6)


def test_zyz_angles_unitary():
    z0, y, z1 = 0.3, 0.7, -0.2
    g = PhasedXZGate.from_zyz_angles(z0, y, z1)
    u = cirq.unitary(cirq.Circuit(cirq.rz(z0)(Q), cirq.ry(y)(Q), cirq.rz(z1)(Q)))
    assert_allclose_up_to_global_phase(cirq.unitary(g), u, atol=1e-10)


def test_zyz_angles_matches_exponents():
    z0, y, z1 = 0.11, 0.22, 0.33
    assert PhasedXZGate.from_zyz_angles(z0, y, z1) == PhasedXZGate.from_zyz_exponents(
        z0 / np.pi, y / np.pi, z1 / np.pi
    )


# ---------------------------------------------------------------------------
# from_matrix
# ---------------------------------------------------------------------------


def test_from_matrix_roundtrip():
    rng = np.random.RandomState(0)
    for _ in range(10):
        m = random_special_unitary(2, random_state=rng)
        g = PhasedXZGate.from_matrix(m)
        assert_allclose_up_to_global_phase(cirq.unitary(g), m, atol=1e-10)


def test_from_matrix_known_gate():
    g = _gate(x=0.5, z=0.25, a=0.1)
    recovered = PhasedXZGate.from_matrix(cirq.unitary(g))
    assert recovered == recovered._canonical()
    for attr in ('x_exponent', 'z_exponent', 'axis_phase_exponent'):
        assert getattr(recovered, attr) == pytest.approx(getattr(g, attr), abs=1e-9)


def test_from_matrix_returns_canonical():
    rng = np.random.RandomState(3)
    for _ in range(10):
        m = random_special_unitary(2, random_state=rng)
        g = PhasedXZGate.from_matrix(m)
        assert g == g._canonical()
        assert 0 <= g.x_exponent <= 1


def test_from_matrix_non_special_unitary():
    # A global phase is dropped; the recovered gate is only defined up to phase.
    m = np.array([[1, 0], [0, 1j]], dtype=complex)
    g = PhasedXZGate.from_matrix(m)
    assert isinstance(g, PhasedXZGate)
    assert_allclose_up_to_global_phase(cirq.unitary(g), m, atol=1e-10)


def test_from_matrix_identity():
    g = PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
    assert_allclose_up_to_global_phase(cirq.unitary(g), np.eye(2), atol=1e-10)


# ---------------------------------------------------------------------------
# with_z_exponent
# ---------------------------------------------------------------------------


def test_with_z_exponent():
    g = _gate(x=0.5, z=0.25, a=0.1)
    h = g.with_z_exponent(0.9)
    assert h.z_exponent == 0.9
    assert h.x_exponent == g.x_exponent
    assert h.axis_phase_exponent == g.axis_phase_exponent
    assert g.z_exponent == 0.25  # unchanged


def test_with_z_exponent_symbolic():
    t = sympy.Symbol('t')
    g = _gate().with_z_exponent(t)
    assert g.z_exponent is t
    assert cirq.is_parameterized(g)


# ---------------------------------------------------------------------------
# __pow__
# ---------------------------------------------------------------------------


def test_pow_one_returns_self():
    g = _gate()
    assert g**1 is g


def test_pow_minus_one_is_inverse():
    g = _gate(x=0.5, z=0.25, a=0.1)
    inv = g**-1
    assert isinstance(inv, PhasedXZGate)
    assert inv.x_exponent == -0.5
    assert inv.z_exponent == -0.25
    assert inv.axis_phase_exponent == pytest.approx(0.1 + 0.25)
    assert_allclose_up_to_global_phase(
        cirq.unitary(g) @ cirq.unitary(inv), np.eye(2), atol=1e-10
    )


def test_pow_unsupported():
    g = _gate()
    with pytest.raises(TypeError):
        _ = g**2


def test_pow_minus_one_self_inverse_up_to_value():
    g = _gate(x=0.5, z=0.25, a=0.1)
    assert (g**-1) ** -1 == g


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


def test_decompose_unitary_equivalence():
    g = _gate(x=0.5, z=0.25, a=0.1)
    ops = list(cirq.decompose_once(g(Q)))
    assert len(ops) == 3
    assert_allclose_up_to_global_phase(
        cirq.unitary(cirq.Circuit(ops)), cirq.unitary(g), atol=1e-10
    )


def test_decompose_structure():
    g = _gate(x=0.5, z=0.25, a=0.1)
    ops = list(cirq.decompose_once(g(Q)))
    assert ops[0] == (cirq.Z**-0.1).on(Q)
    assert ops[1] == (cirq.X**0.5).on(Q)
    assert ops[2] == (cirq.Z**0.35).on(Q)


# ---------------------------------------------------------------------------
# Parameter resolution
# ---------------------------------------------------------------------------


def test_resolve_parameters():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=t / 2, axis_phase_exponent=t)
    r = cirq.resolve_parameters(g, {'t': 0.5})
    assert isinstance(r, PhasedXZGate)
    assert r.x_exponent == 0.5
    assert r.z_exponent == 0.25
    assert r.axis_phase_exponent == 0.5


def test_resolve_parameters_recursive():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0, axis_phase_exponent=0)
    r = cirq.resolve_parameters(g, {'t': sympy.Symbol('s')}, recursive=True)
    assert cirq.is_parameterized(r)


def test_parameter_names():
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    g = PhasedXZGate(x_exponent=t, z_exponent=s / 2, axis_phase_exponent=t + s)
    assert cirq.parameter_names(g) == {'t', 's'}


def test_resolve_complex_raises():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0, axis_phase_exponent=0)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'t': 1j})


def test_resolve_int_becomes_float():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=t, axis_phase_exponent=t)
    r = cirq.resolve_parameters(g, {'t': 2})
    assert isinstance(r.x_exponent, float)


# ---------------------------------------------------------------------------
# phase_by
# ---------------------------------------------------------------------------


def test_phase_by():
    g = _gate(x=0.5, z=0.25, a=0.1)
    p = cirq.phase_by(g, 1 / 8, 0)
    assert p.axis_phase_exponent == pytest.approx(0.1 + 0.25)
    assert p.x_exponent == g.x_exponent
    assert p.z_exponent == g.z_exponent


def test_phase_by_does_not_mutate():
    g = _gate()
    cirq.phase_by(g, 0.25, 0)
    assert g.axis_phase_exponent == 0.1


def test_phase_by_nonzero_qubit_asserts():
    g = _gate()
    with pytest.raises(AssertionError):
        cirq.phase_by(g, 0.1, 1)


# ---------------------------------------------------------------------------
# pauli_expansion
# ---------------------------------------------------------------------------


def test_pauli_expansion_values():
    g = _gate(x=0.3, z=0.4, a=0.2)
    x_angle = np.pi * 0.3 / 2
    z_angle = np.pi * 0.4 / 2
    axis_angle = np.pi * 0.2
    phase = np.exp(1j * (x_angle + z_angle))
    cx, sx = np.cos(x_angle), np.sin(x_angle)
    expected = {
        'I': phase * cx * np.cos(z_angle),
        'X': -1j * phase * sx * np.cos(z_angle + axis_angle),
        'Y': -1j * phase * sx * np.sin(z_angle + axis_angle),
        'Z': -1j * phase * cx * np.sin(z_angle),
    }
    got = cirq.pauli_expansion(g)
    for k, v in expected.items():
        assert got[k] == pytest.approx(v, abs=1e-12)


def test_pauli_expansion_reconstructs_unitary():
    g = _gate(x=0.3, z=0.4, a=0.2)
    pe = cirq.pauli_expansion(g)
    paulis = {
        'I': np.eye(2),
        'X': np.array([[0, 1], [1, 0]]),
        'Y': np.array([[0, -1j], [1j, 0]]),
        'Z': np.array([[1, 0], [0, -1]]),
    }
    recon = sum(pe[k] * paulis[k] for k in 'IXYZ')
    assert_allclose_up_to_global_phase(recon, cirq.unitary(g), atol=1e-10)


def test_pauli_expansion_parameterized_returns_notimplemented():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0, axis_phase_exponent=0)
    with pytest.raises(TypeError):
        cirq.pauli_expansion(g)
    assert g._pauli_expansion_() is NotImplemented


# ---------------------------------------------------------------------------
# Circuit diagram / str / repr
# ---------------------------------------------------------------------------


def test_str_format():
    g = _gate(x=0.5, z=0.25, a=0.1)
    assert str(g) == 'PhXZ(a=0.1,x=0.5,z=0.25)'


def test_circuit_diagram_info():
    g = _gate(x=0.5, z=0.25, a=0.1)
    assert cirq.circuit_diagram_info(g).wire_symbols == ('PhXZ(a=0.1,x=0.5,z=0.25)',)


def test_str_symbolic():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert 't' in str(g)


def test_repr_roundtrip():
    g = _gate(x=0.5, z=0.25, a=0.1)
    assert eval(repr(g)) == g


def test_repr_format():
    g = _gate(x=0.5, z=0.25, a=0.1)
    assert repr(g) == (
        'cirq.PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.5, z_exponent=0.25)'
    )


def test_repr_symbolic_roundtrip():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert eval(repr(g)) == g


# ---------------------------------------------------------------------------
# JSON serialization
# ---------------------------------------------------------------------------


def test_json_roundtrip():
    g = _gate(x=0.5, z=0.25, a=0.1)
    assert cirq.read_json(json_text=cirq.to_json(g)) == g


def test_json_dict_keys():
    g = _gate()
    d = g._json_dict_()
    assert set(d.keys()) == {'axis_phase_exponent', 'x_exponent', 'z_exponent'}


def test_json_symbolic_roundtrip():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.read_json(json_text=cirq.to_json(g)) == g


# ---------------------------------------------------------------------------
# QASM
# ---------------------------------------------------------------------------


def test_qasm_output():
    g = _gate(x=0.5, z=0.25, a=0.1)
    qasm = cirq.qasm(cirq.Circuit(g(Q)))
    assert qasm.startswith('// Generated from Cirq')
    assert 'u3(' in qasm
    # QasmUGate(lmda=0.5 - 0.1 = 0.4, theta=0.5, phi=0.25 + 0.1 - 0.5 = -0.15 -> 1.85)
    assert 'u3(pi*0.5,pi*1.85,pi*0.4)' in qasm


# ---------------------------------------------------------------------------
# Stabilizer / clifford
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.0, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (1.0, 0.0, 0.25),
    ],
)
def test_has_stabilizer_effect_true(x, z, a):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.has_stabilizer_effect(g)


def test_has_stabilizer_effect_false():
    g = _gate(x=0.3, z=0.4, a=0.2)
    assert not cirq.has_stabilizer_effect(g)


def test_has_stabilizer_effect_parameterized_false():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0, axis_phase_exponent=0)
    assert not cirq.has_stabilizer_effect(g)


def test_stabilizer_matches_clifford_check():
    # If has_stabilizer_effect, conjugation maps Paulis to +/- other Paulis.
    paulis = [
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.array([[1, 0], [0, -1]]),
    ]
    rng = np.random.RandomState(11)
    for _ in range(20):
        x = float(rng.choice([0.0, 0.5, 1.0, 1.5]))
        z = float(rng.choice([0.0, 0.5, 1.0, 1.5]))
        a = float(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, 1.5]))
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        if cirq.has_stabilizer_effect(g):
            u = cirq.unitary(g)
            for p in paulis[1:]:
                conj = u @ p @ u.conj().T
                # conj must equal +/- a Pauli matrix
                assert any(
                    np.allclose(conj, s * q, atol=1e-8) or np.allclose(conj, 1j * s * q, atol=1e-8)
                    for q in paulis
                    for s in (1, -1)
                ), conj


def test_canonical_clifford_none_for_non_clifford():
    g = _gate(x=0.3, z=0.4, a=0.2)
    assert g.canonical_clifford() is None


def test_canonical_clifford_returns_self_when_canonical():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is g


def test_canonical_clifford_snaps_small_error():
    g = PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c.x_exponent == 0.5
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == 0.0


def test_canonical_clifford_unitary_equivalence():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=1.0, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert_allclose_up_to_global_phase(cirq.unitary(c), cirq.unitary(g), atol=1e-10)


def test_clifford_as_phasedzx_params_cached():
    a = _clifford_as_phasedzx_params()
    b = _clifford_as_phasedzx_params()
    assert a is b
    assert isinstance(a, frozenset)
    assert (0.5, 0.0, 0.0) in a
    assert (0.3, 0.4, 0.2) not in a
