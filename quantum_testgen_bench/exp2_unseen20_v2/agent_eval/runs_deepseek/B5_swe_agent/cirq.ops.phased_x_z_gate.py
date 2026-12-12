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
from cirq.ops import phased_x_z_gate as pxz_module
from cirq.ops.phased_x_z_gate import PhasedXZGate


def _gate(x=0.5, z=0.25, a=0.1):
    return PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)


# ---------------------------------------------------------------------------
# Construction / properties
# ---------------------------------------------------------------------------


def test_constructor_stores_exponents():
    g = _gate(0.5, 0.25, 0.1)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.1


def test_constructor_is_keyword_only():
    with pytest.raises(TypeError):
        PhasedXZGate(0.5, 0.25, 0.1)  # type: ignore[misc]


def test_num_qubits():
    assert _gate().num_qubits() == 1
    assert _gate()._num_qubits_() == 1


def test_properties_are_read_only():
    g = _gate()
    with pytest.raises(AttributeError):
        g.x_exponent = 0.9  # type: ignore[misc]


def test_parameterized_properties():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    assert g.x_exponent is x
    assert g.z_exponent == 0.1
    assert g.axis_phase_exponent == 0.2


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x,z,a,expected',
    [
        (0.5, 0.25, 0.1, (0.5, 0.25, 0.1)),
        (-0.5, 0.25, 0.1, (0.5, 0.25, -0.9)),  # approx
        (0.5, -0.25, 0.1, (0.5, -0.25, 0.1)),
        (1.0, 0.5, 0.1, (1.0, 0.0, 0.35)),
        (0.0, 0.5, 0.1, (0.0, 0.5, 0.0)),
        (1.5, 0.5, 0.1, (0.5, 0.5, -0.9)),  # approx
        (2.5, 0.5, 0.1, (0.5, 0.5, 0.1)),
        (0.5, 2.5, 0.1, (0.5, 0.5, 0.1)),
        (0.5, 0.25, 2.5, (0.5, 0.25, 0.5)),
    ],
)
def test_canonical(x, z, a, expected):
    c = _gate(x, z, a)._canonical()
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == pytest.approx(expected)


def test_canonical_x_in_unit_interval():
    for x in np.linspace(-3, 3, 25):
        c = _gate(x, 0.3, 0.2)._canonical()
        assert 0.0 <= c.x_exponent <= 1.0


def test_canonical_z_in_range():
    for z in np.linspace(-3, 3, 25):
        c = _gate(0.5, z, 0.2)._canonical()
        assert -1.0 < c.z_exponent <= 1.0


def test_canonical_a_in_range():
    for a in np.linspace(-3, 3, 25):
        c = _gate(0.5, 0.3, a)._canonical()
        assert -1.0 < c.axis_phase_exponent <= 1.0


def test_canonical_preserves_unitary():
    rng = np.random.default_rng(1234)
    for _ in range(20):
        g = _gate(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3))
        assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(g._canonical()))


def test_canonical_parameterized_untouched():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.x_exponent is x
    assert c.z_exponent == 0.1
    assert c.axis_phase_exponent == 0.2


# ---------------------------------------------------------------------------
# Equality / hashing
# ---------------------------------------------------------------------------


def test_equality_same():
    assert _gate() == _gate()


def test_equality_modulo_period():
    # z exponent is periodic with period 2.
    assert _gate(0.5, 0.25, 0.1) == _gate(0.5, 2.25, 0.1)
    assert _gate(0.5, 0.25, 0.1) == _gate(0.5, -1.75, 0.1)


def test_inequality():
    assert _gate() != _gate(0.5, 0.25, 0.2)
    assert _gate() != _gate(0.6, 0.25, 0.1)
    assert _gate() != _gate(0.5, 0.3, 0.1)


def test_equality_other_type():
    assert _gate() != cirq.X
    assert _gate() != 5


def test_hash_consistent_with_equality():
    assert hash(_gate(0.5, 0.25, 0.1)) == hash(_gate(0.5, 2.25, 0.1))
    assert len({_gate(0.5, 0.25, 0.1), _gate(0.5, 2.25, 0.1)}) == 1


def test_equality_parameterized():
    x = sympy.Symbol('x')
    g1 = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    g2 = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    g3 = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.3)
    assert g1 == g2
    assert g1 != g3


# ---------------------------------------------------------------------------
# Unitary
# ---------------------------------------------------------------------------


def test_unitary_matches_formula():
    x, z, a = 0.3, 0.4, 0.2
    g = _gate(x, z, a)
    u = cirq.unitary(g)
    ucx = 1j**x * (1j**x).real
    usx = -1j * (1j**x) * (1j**x).imag
    expected = np.array(
        [[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]]
    )
    np.testing.assert_allclose(u, expected, atol=1e-12)


def test_unitary_is_unitary():
    rng = np.random.default_rng(7)
    for _ in range(10):
        g = _gate(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2))
        u = cirq.unitary(g)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-12)


@pytest.mark.parametrize('x', [0.5, 1.5, -0.5, 2.5, -1.5])
def test_unitary_half_integer_x_no_roundoff(x):
    g = _gate(x, 0.3, 0.2)
    u = cirq.unitary(g)
    # ucx should be exactly 0.5 + 0.5j*(-1)**floor(x)
    ucx = 0.5 + 0.5j * (-1) ** math.floor(x)
    assert u[0, 0] == ucx


def test_unitary_identity():
    g = _gate(0.0, 0.0, 0.0)
    np.testing.assert_allclose(cirq.unitary(g), np.eye(2), atol=1e-12)


def test_unitary_parameterized_returns_none():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    assert g._unitary_() is None
    assert not cirq.has_unitary(g)


def test_has_unitary():
    assert cirq.has_unitary(_gate())
    assert _gate()._has_unitary_()


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


def test_decompose_structure():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.1)
    ops = list(cirq.decompose(g(q)))
    assert len(ops) == 3
    assert ops[0] == (cirq.Z**-0.1).on(q)
    assert ops[1] == (cirq.X**0.5).on(q)
    assert ops[2] == (cirq.Z**0.35).on(q)


def test_decompose_unitary_equivalent():
    q = cirq.LineQubit(0)
    rng = np.random.default_rng(99)
    for _ in range(10):
        g = _gate(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2))
        circuit = cirq.Circuit(cirq.decompose(g(q)))
        assert cirq.allclose_up_to_global_phase(cirq.unitary(circuit), cirq.unitary(g))


# ---------------------------------------------------------------------------
# Power
# ---------------------------------------------------------------------------


def test_pow_one_returns_self():
    g = _gate()
    assert g**1 is g


def test_pow_minus_one():
    g = _gate(0.5, 0.25, 0.1)
    inv = g**-1
    assert inv == PhasedXZGate(x_exponent=-0.5, z_exponent=-0.25, axis_phase_exponent=0.35)


def test_pow_minus_one_is_inverse():
    rng = np.random.default_rng(3)
    for _ in range(10):
        g = _gate(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2))
        prod = cirq.unitary(g) @ cirq.unitary(g**-1)
        np.testing.assert_allclose(prod, np.eye(2), atol=1e-12)


def test_pow_unsupported():
    g = _gate()
    with pytest.raises(TypeError):
        g**2


# ---------------------------------------------------------------------------
# Parameterization
# ---------------------------------------------------------------------------


def test_is_parameterized():
    x = sympy.Symbol('x')
    assert not cirq.is_parameterized(_gate())
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=0.1, z_exponent=x, axis_phase_exponent=0.2))
    assert cirq.is_parameterized(PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=x))


def test_parameter_names():
    x, y, z = sympy.symbols('x y z')
    g = PhasedXZGate(x_exponent=x, z_exponent=y, axis_phase_exponent=z)
    assert cirq.parameter_names(g) == {'x', 'y', 'z'}


def test_resolve_parameters():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    resolved = cirq.resolve_parameters(g, {'x': 0.5})
    assert resolved == _gate(0.5, 0.1, 0.2)
    assert isinstance(resolved.x_exponent, float)


def test_resolve_parameters_int_becomes_float():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    resolved = cirq.resolve_parameters(g, {'x': 1})
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 1.0


@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_resolve_parameters_complex_raises(field):
    x = sympy.Symbol('x')
    kwargs = {'x_exponent': 0.1, 'z_exponent': 0.2, 'axis_phase_exponent': 0.3}
    kwargs[field] = x
    g = PhasedXZGate(**kwargs)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'x': 1 + 2j})


# ---------------------------------------------------------------------------
# Phase by
# ---------------------------------------------------------------------------


def test_phase_by():
    g = _gate(0.5, 0.25, 0.1)
    phased = cirq.phase_by(g, 0.1, 0)
    assert phased.x_exponent == 0.5
    assert phased.z_exponent == 0.25
    assert phased.axis_phase_exponent == pytest.approx(0.3)


def test_phase_by_asserts_qubit_index():
    g = _gate()
    with pytest.raises(AssertionError):
        g._phase_by_(0.1, 1)


# ---------------------------------------------------------------------------
# Pauli expansion
# ---------------------------------------------------------------------------


def test_pauli_expansion_matches_unitary():
    rng = np.random.default_rng(11)
    for _ in range(10):
        g = _gate(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2))
        expansion = cirq.pauli_expansion(g)
        reconstructed = sum(
            coeff * cirq.unitary(getattr(cirq, name)) for name, coeff in expansion.items()
        )
        np.testing.assert_allclose(reconstructed, cirq.unitary(g), atol=1e-12)


def test_pauli_expansion_identity():
    g = _gate(0.0, 0.0, 0.0)
    expansion = cirq.pauli_expansion(g)
    assert np.isclose(expansion['I'], 1.0)
    assert np.isclose(expansion['X'], 0.0)
    assert np.isclose(expansion['Y'], 0.0)
    assert np.isclose(expansion['Z'], 0.0)


def test_pauli_expansion_parameterized_not_implemented():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    assert g._pauli_expansion_() is NotImplemented


# ---------------------------------------------------------------------------
# Stabilizer / Clifford
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.0, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (1.0, 0.0, 0.25),
        (1.0, 0.0, 0.5),
        (0.5, 0.0, 1.0),
    ],
)
def test_has_stabilizer_effect_true(x, z, a):
    assert cirq.has_stabilizer_effect(_gate(x, z, a))


@pytest.mark.parametrize('x,z,a', [(0.5, 0.0, 0.1), (0.3, 0.0, 0.0), (1.0, 0.0, 0.1)])
def test_has_stabilizer_effect_false(x, z, a):
    assert not cirq.has_stabilizer_effect(_gate(x, z, a))


def test_has_stabilizer_effect_parameterized_false():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not g._has_stabilizer_effect_()


def test_canonical_clifford_returns_self_when_exact():
    g = _gate(0.5, 0.0, 0.0)
    assert g.canonical_clifford() is g


def test_canonical_clifford_rounds():
    g = _gate(0.5 + 1e-9, 0.0, 0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c == _gate(0.5, 0.0, 0.0)


def test_canonical_clifford_none_for_non_clifford():
    assert _gate(0.3, 0.0, 0.0).canonical_clifford() is None


# ---------------------------------------------------------------------------
# from_zyz / from_matrix
# ---------------------------------------------------------------------------


def test_from_zyz_exponents():
    g = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.2, z1=0.3)
    assert g == PhasedXZGate(x_exponent=0.2, z_exponent=0.4, axis_phase_exponent=0.4)


def test_from_zyz_angles():
    g = PhasedXZGate.from_zyz_angles(z0_rad=0.1 * np.pi, y_rad=0.2 * np.pi, z1_rad=0.3 * np.pi)
    assert g == PhasedXZGate.from_zyz_exponents(0.1, 0.2, 0.3)


def test_from_zyz_unitary_equivalent():
    z0, y, z1 = 0.3, 0.7, -0.2
    g = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    # Equivalent to Z^z0 Y^y Z^z1 in time order, i.e. matrix product
    # Z^z1 @ Y^y @ Z^z0.
    expected = (
        cirq.unitary(cirq.Z**z1) @ cirq.unitary(cirq.Y**y) @ cirq.unitary(cirq.Z**z0)
    )
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), expected)


def test_from_matrix_roundtrip():
    rng = np.random.default_rng(2024)
    for _ in range(20):
        g = _gate(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2))
        u = cirq.unitary(g)
        g2 = PhasedXZGate.from_matrix(u)
        assert cirq.allclose_up_to_global_phase(cirq.unitary(g2), u)


def test_from_matrix_identity():
    g = PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), np.eye(2))


# ---------------------------------------------------------------------------
# with_z_exponent
# ---------------------------------------------------------------------------


def test_with_z_exponent():
    g = _gate(0.5, 0.25, 0.1)
    g2 = g.with_z_exponent(0.7)
    assert g2 == PhasedXZGate(x_exponent=0.5, z_exponent=0.7, axis_phase_exponent=0.1)
    assert g2.x_exponent == 0.5
    assert g2.axis_phase_exponent == 0.1


def test_with_z_exponent_parameterized():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.1)
    g2 = g.with_z_exponent(0.7)
    assert g2.x_exponent is x
    assert g2.z_exponent == 0.7


# ---------------------------------------------------------------------------
# Repr / str / diagram / json / qasm
# ---------------------------------------------------------------------------


def test_repr():
    g = _gate(0.5, 0.25, 0.1)
    assert repr(g) == (
        'cirq.PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.5, z_exponent=0.25)'
    )
    assert eval(repr(g), {'cirq': cirq}) == g


def test_repr_parameterized():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    assert 'sympy.Symbol' in repr(g)


def test_str():
    g = _gate(0.5, 0.25, 0.1)
    assert str(g) == 'PhXZ(a=0.1,x=0.5,z=0.25)'


def test_circuit_diagram():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(_gate(0.5, 0.25, 0.1)(q))
    assert 'PhXZ(a=0.1,x=0.5,z=0.25)' in str(circuit)


def test_json_roundtrip():
    g = _gate(0.5, 0.25, 0.1)
    assert cirq.read_json(json_text=cirq.to_json(g)) == g


def test_json_dict():
    g = _gate(0.5, 0.25, 0.1)
    assert g._json_dict_() == {
        'axis_phase_exponent': 0.1,
        'x_exponent': 0.5,
        'z_exponent': 0.25,
    }


def test_qasm():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(_gate(0.5, 0.25, 0.1)(q))
    qasm = cirq.qasm(circuit)
    assert 'u3(' in qasm


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def test_canonical_xza_mod_2_matches_canonical():
    rng = np.random.default_rng(55)
    for _ in range(50):
        x = rng.uniform(-3, 3)
        z = rng.uniform(-3, 3)
        a = rng.uniform(-3, 3)
        cx, cz, ca = pxz_module._canonical_xza_mod_2(x, z, a)
        c = _gate(x, z, a)._canonical()
        assert np.isclose(cx, c.x_exponent % 2)
        assert np.isclose(cz, c.z_exponent % 2)
        assert np.isclose(ca, c.axis_phase_exponent % 2)


def test_clifford_as_phasedzx_params_is_frozenset():
    params = pxz_module._clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    # cached
    assert pxz_module._clifford_as_phasedzx_params() is params


def test_canonical_xza_mod_2_zero_x_resets_axis():
    assert pxz_module._canonical_xza_mod_2(0.0, 0.5, 0.3) == (0.0, 0.5, 0.0)


# ---------------------------------------------------------------------------
# Additional edge cases / branch coverage
# ---------------------------------------------------------------------------


def test_canonical_x_one_z_nonzero_merges_axis():
    # For 180 degree X rotations, axis phase and z exponent overlap.
    c = _gate(1.0, 0.5, 0.1)._canonical()
    assert c.x_exponent == 1.0
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == pytest.approx(0.35)


def test_canonical_x_zero_ignores_axis():
    c = _gate(0.0, 0.5, 0.7)._canonical()
    assert c.x_exponent == 0.0
    assert c.axis_phase_exponent == 0.0


def test_canonical_sympy_z_with_x_one():
    z = sympy.Symbol('z')
    g = PhasedXZGate(x_exponent=1.0, z_exponent=z, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.x_exponent == 1.0
    assert c.z_exponent == 0
    assert sympy.simplify(c.axis_phase_exponent - (z / 2 + 0.2)) == 0


def test_canonical_sympy_x_untouched():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.x_exponent is x
    assert c.z_exponent == 0.1
    assert c.axis_phase_exponent == 0.2


def test_canonical_sympy_a_untouched():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.1, axis_phase_exponent=a)
    c = g._canonical()
    assert c.axis_phase_exponent is a


def test_value_equality_values_parameterized_uses_raw():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    assert g._value_equality_values_() == (x, 0.1, 0.2)


def test_value_equality_values_non_parameterized_periodic():
    g = _gate(0.5, 0.25, 0.1)
    vals = g._value_equality_values_()
    assert all(isinstance(v, cirq.PeriodicValue) for v in vals)
    assert [v.period for v in vals] == [2, 2, 2]


def test_decompose_parameterized():
    x = sympy.Symbol('x')
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    ops = list(cirq.decompose(g(q)))
    assert len(ops) == 3
    assert ops[1] == (cirq.X**x).on(q)


def test_pow_minus_one_parameterized():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    inv = g**-1
    assert inv.x_exponent == -x
    assert inv.z_exponent == -0.1
    assert inv.axis_phase_exponent == pytest.approx(0.3)


def test_pow_minus_one_twice_is_identity_up_to_phase():
    rng = np.random.default_rng(42)
    for _ in range(10):
        g = _gate(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2))
        double_inv = (g**-1) ** -1
        assert cirq.allclose_up_to_global_phase(cirq.unitary(double_inv), cirq.unitary(g))


def test_from_matrix_clifford():
    g = PhasedXZGate.from_matrix(cirq.unitary(cirq.H))
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(cirq.H))
    assert cirq.has_stabilizer_effect(g)


def test_from_matrix_returns_canonical():
    rng = np.random.default_rng(8)
    for _ in range(10):
        g = _gate(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2))
        g2 = PhasedXZGate.from_matrix(cirq.unitary(g))
        assert 0.0 <= g2.x_exponent <= 1.0
        assert -1.0 < g2.z_exponent <= 1.0
        assert -1.0 < g2.axis_phase_exponent <= 1.0


def test_has_stabilizer_effect_all_clifford_params():
    for x, z, a in pxz_module._clifford_as_phasedzx_params():
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(g), (x, z, a)


def test_canonical_clifford_returns_equivalent_gate():
    g = _gate(0.5 + 1e-9, 0.0, 0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert cirq.allclose_up_to_global_phase(cirq.unitary(c), cirq.unitary(g))


def test_qasm_matches_u3_parameters():
    q = cirq.LineQubit(0)
    g = _gate(0.5, 0.25, 0.1)
    qasm = cirq.qasm(cirq.Circuit(g(q)))
    # lmda = 0.5 - a, theta = x, phi = z + a - 0.5
    assert 'u3(pi*0.5,pi*1.85,pi*0.4)' in qasm


def test_str_parameterized():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    assert 'x' in str(g)


def test_gate_is_hashable_in_set():
    gates = {_gate(0.5, 0.25, 0.1), _gate(0.5, 0.25, 0.1), _gate(0.6, 0.25, 0.1)}
    assert len(gates) == 2


def test_unitary_global_phase_consistency_with_decompose():
    q = cirq.LineQubit(0)
    g = _gate(0.3, 0.4, 0.2)
    circuit = cirq.Circuit(cirq.decompose(g(q)))
    assert cirq.allclose_up_to_global_phase(cirq.unitary(circuit), cirq.unitary(g))


def test_phase_by_accumulates():
    g = _gate(0.5, 0.25, 0.1)
    p1 = cirq.phase_by(g, 0.1, 0)
    p2 = cirq.phase_by(p1, 0.1, 0)
    assert p2.axis_phase_exponent == pytest.approx(0.5)
    assert p2.x_exponent == 0.5
    assert p2.z_exponent == 0.25


def test_resolve_parameters_recursive():
    x, y = sympy.symbols('x y')
    g = PhasedXZGate(x_exponent=x, z_exponent=y, axis_phase_exponent=0.2)
    resolved = cirq.resolve_parameters(g, {'x': y, 'y': 0.5}, recursive=True)
    assert resolved.x_exponent == 0.5
    assert resolved.z_exponent == 0.5


def test_canonical_xza_mod_2_x_one_z_nonzero():
    x, z, a = pxz_module._canonical_xza_mod_2(1.0, 0.5, 0.1)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.35 % 2)


def test_canonical_xza_mod_2_negative_x():
    x, z, a = pxz_module._canonical_xza_mod_2(-0.5, 0.25, 0.1)
    assert x == 0.5
    assert z == 0.25
    assert a == pytest.approx(1.1 % 2)


def test_resolve_parameters_numpy_int():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    resolved = cirq.resolve_parameters(g, {'x': np.int64(1)})
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 1.0


def test_resolve_parameters_complex_with_zero_imag_raises():
    # A python complex is numbers.Complex but not numbers.Real, so it is rejected.
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.1, axis_phase_exponent=0.2)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'x': complex(0.5, 0)})


def test_resolve_parameters_no_symbols_returns_equal_gate():
    g = _gate(0.5, 0.25, 0.1)
    resolved = cirq.resolve_parameters(g, {'x': 0.9})
    assert resolved == g


def test_unitary_global_phase_relation_to_phased_x_pow():
    # PhasedXZGate(x, z=0, a) should equal PhasedXPowGate(phase_exponent=a, exponent=x)
    # up to global phase.
    g = _gate(0.3, 0.0, 0.2)
    px = cirq.PhasedXPowGate(phase_exponent=0.2, exponent=0.3)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(px))


def test_z_exponent_only_gate_is_z_pow():
    g = _gate(0.0, 0.4, 0.0)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(cirq.Z**0.4))


def test_x_exponent_only_gate_is_x_pow():
    g = _gate(0.4, 0.0, 0.0)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(cirq.X**0.4))


def test_axis_phase_rotates_rotation_axis():
    # a=0.5 rotates the X axis to the Y axis.
    g = _gate(0.4, 0.0, 0.5)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(g), cirq.unitary(cirq.Y**0.4))
