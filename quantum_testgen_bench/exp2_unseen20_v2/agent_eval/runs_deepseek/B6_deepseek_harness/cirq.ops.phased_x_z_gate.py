# Copyright 2024 The Cirq Developers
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

"""Deterministic pytest suite for ``cirq.ops.phased_x_z_gate``."""

from __future__ import annotations

import numpy as np
import pytest
import sympy

import cirq
from cirq.ops import phased_x_z_gate as pxz
from cirq.ops.phased_x_z_gate import PhasedXZGate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# A few deterministic, non-trivial exponent triples.
GENERIC_TRIPLES = [
    (0.37, -0.21, 0.9),
    (0.5, 0.25, 0.1),
    (-0.75, 1.3, -0.4),
    (1.25, -1.75, 2.6),
    (0.0, 0.5, 0.25),
    (1.0, 0.0, 0.0),
]


def expected_unitary(x: float, z: float, a: float) -> np.ndarray:
    """Closed-form unitary from the ``PhasedXZGate`` docstring."""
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


def assert_global_phase_close(actual: np.ndarray, expected: np.ndarray, atol: float = 1e-8):
    assert cirq.allclose_up_to_global_phase(actual, expected, atol=atol)


# ---------------------------------------------------------------------------
# Construction and basic properties
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_stores_exponents_exactly(self):
        gate = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
        assert gate.x_exponent == 0.25
        assert gate.z_exponent == 0.5
        assert gate.axis_phase_exponent == 0.75

    def test_keyword_only(self):
        with pytest.raises(TypeError):
            PhasedXZGate(0.1, 0.2, 0.3)  # type: ignore[misc]

    def test_is_gate_subclass(self):
        assert issubclass(PhasedXZGate, cirq.Gate)
        assert isinstance(PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3), cirq.Gate)

    def test_exported_from_top_level_cirq(self):
        assert cirq.PhasedXZGate is PhasedXZGate

    def test_num_qubits(self):
        gate = PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
        assert gate._num_qubits_() == 1
        assert cirq.num_qubits(gate) == 1

    def test_integer_exponents_match_float(self):
        for x, z, a in [(1, 0, 0), (0, 1, 0), (-1, 2, 1)]:
            int_gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
            float_gate = PhasedXZGate(
                x_exponent=float(x), z_exponent=float(z), axis_phase_exponent=float(a)
            )
            assert_global_phase_close(cirq.unitary(int_gate), cirq.unitary(float_gate))

    def test_properties_are_read_only(self):
        gate = PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
        with pytest.raises(AttributeError):
            gate.x_exponent = 0.4  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------


class TestCanonicalization:
    @pytest.mark.parametrize(
        'x,z,a,expected',
        [
            # Negative x is folded into a positive rotation plus an axis shift.
            (-0.5, 0.3, 0.1, (0.5, 0.3, -0.9)),
            # x > 1 reflects around 1.
            (1.5, 0.5, 0.2, (0.5, 0.5, -0.8)),
            # x == 0 makes the axis phase irrelevant.
            (0.0, 0.7, 0.3, (0.0, 0.7, 0.0)),
            # x == 2 collapses to 0.
            (2.0, 0.0, 0.0, (0.0, 0.0, 0.0)),
            # For a 180 degree X rotation the Z and axis phase overlap.
            (1.0, 0.5, 0.0, (1.0, 0.0, 0.25)),
            # Z and axis phase reduced into (-1, 1].
            (0.5, -1.5, 2.5, (0.5, 0.5, 0.5)),
            (0.5, 2.5, -2.5, (0.5, 0.5, -0.5)),
        ],
    )
    def test_canonical_values(self, x, z, a, expected):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = gate._canonical()
        assert isinstance(c, PhasedXZGate)
        assert c.x_exponent == pytest.approx(expected[0], abs=1e-12)
        assert c.z_exponent == pytest.approx(expected[1], abs=1e-12)
        assert c.axis_phase_exponent == pytest.approx(expected[2], abs=1e-12)

    def test_canonical_is_idempotent_for_numeric(self):
        for x, z, a in GENERIC_TRIPLES:
            gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
            once = gate._canonical()
            twice = once._canonical()
            assert once == twice

    def test_canonical_not_parameterized(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.1, axis_phase_exponent=0.2)
        c = gate._canonical()
        # Symbolic exponents are left untouched.
        assert c.x_exponent == t
        assert c.z_exponent == 0.1
        assert c.axis_phase_exponent == 0.2

    def test_canonical_numeric_x_with_symbolic_z(self):
        # Numeric x == 1 folds the symbolic z into the axis phase.
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=1.0, z_exponent=t, axis_phase_exponent=0.0)
        c = gate._canonical()
        assert c.x_exponent == 1.0
        assert c.z_exponent == 0.0
        assert c.axis_phase_exponent == t / 2

    def test_canonical_keeps_value_equality_for_parameterized(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.1, axis_phase_exponent=0.2)
        assert gate._canonical() == gate

    def test_canonical_zero_x_resets_symbolic_axis_phase(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=0, z_exponent=0.7, axis_phase_exponent=t)
        c = gate._canonical()
        assert c.x_exponent == 0
        assert c.axis_phase_exponent == 0
        assert c.z_exponent == 0.7

    def test_canonical_preserves_unitary_up_to_global_phase(self):
        for x, z, a in GENERIC_TRIPLES:
            gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
            assert_global_phase_close(cirq.unitary(gate._canonical()), cirq.unitary(gate))


# ---------------------------------------------------------------------------
# Unitary / decomposition
# ---------------------------------------------------------------------------


class TestUnitary:
    @pytest.mark.parametrize('x,z,a', GENERIC_TRIPLES)
    def test_matches_closed_form(self, x, z, a):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        np.testing.assert_allclose(cirq.unitary(gate), expected_unitary(x, z, a), atol=1e-12)

    @pytest.mark.parametrize('x,z,a', GENERIC_TRIPLES)
    def test_matrix_is_unitary(self, x, z, a):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        u = cirq.unitary(gate)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-12)

    def test_has_unitary_numeric(self):
        gate = PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
        assert gate._has_unitary_() is True
        assert cirq.has_unitary(gate)

    @pytest.mark.parametrize('x', [-1.5, -0.5, 0.5, 1.5, 2.5])
    def test_half_integer_branch_matches_formula(self, x):
        gate = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)
        np.testing.assert_allclose(cirq.unitary(gate), expected_unitary(x, 0.0, 0.0), atol=1e-12)

    @pytest.mark.parametrize('x', [-1.5, -0.5, 0.5, 1.5, 2.5])
    def test_half_integer_branch_matches_x_power(self, x):
        gate = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)
        assert_global_phase_close(cirq.unitary(gate), cirq.unitary(cirq.X**x))

    def test_general_branch_matches_manual_construction(self):
        x, z, a = 0.37, -0.21, 0.9
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        cpxh = 1j**x
        ucx = cpxh * cpxh.real
        usx = -1j * cpxh * cpxh.imag
        expected = np.array(
            [[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]]
        )
        np.testing.assert_allclose(cirq.unitary(gate), expected, atol=1e-12)

    def test_half_integer_branch_with_phases(self):
        for x, z, a in [(0.5, 0.3, 0.2), (1.5, -0.4, 1.1), (-0.5, 0.25, -0.75)]:
            gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
            np.testing.assert_allclose(
                cirq.unitary(gate), expected_unitary(x, z, a), atol=1e-12
            )

    def test_apply_unitary_protocol(self):
        gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.9)
        state = np.array([1.0, 0.0], dtype=complex)
        args = cirq.ApplyUnitaryArgs(state, np.empty_like(state), (0,))
        result = cirq.apply_unitary(gate, args)
        np.testing.assert_allclose(result, cirq.unitary(gate)[:, 0], atol=1e-12)
        state = np.array([0.0, 1.0], dtype=complex)
        args = cirq.ApplyUnitaryArgs(state, np.empty_like(state), (0,))
        result = cirq.apply_unitary(gate, args)
        np.testing.assert_allclose(result, cirq.unitary(gate)[:, 1], atol=1e-12)


class TestDecomposition:
    def test_decompose_yields_expected_operations(self):
        q = cirq.LineQubit(0)
        a, x, z = 0.1, 0.5, 0.25
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        decomposed = list(gate._decompose_((q,)))
        assert decomposed == [
            (cirq.Z**-a).on(q),
            (cirq.X**x).on(q),
            (cirq.Z ** (a + z)).on(q),
        ]

    @pytest.mark.parametrize('x,z,a', GENERIC_TRIPLES)
    def test_decomposed_circuit_matches_gate(self, x, z, a):
        q = cirq.LineQubit(0)
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        circuit = cirq.Circuit(cirq.decompose(gate(q)))
        assert_global_phase_close(cirq.unitary(circuit), cirq.unitary(gate))

    def test_decompose_uses_first_qubit(self):
        q0, q1 = cirq.LineQubit.range(2)
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        decomposed = list(gate._decompose_((q1, q0)))
        assert all(op.qubits == (q1,) for op in decomposed)


# ---------------------------------------------------------------------------
# Constructors / conversions
# ---------------------------------------------------------------------------


class TestZyzConversions:
    def test_from_zyz_exponents_formula(self):
        gate = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.2, z1=0.3)
        assert gate.axis_phase_exponent == -0.1 + 0.5
        assert gate.x_exponent == 0.2
        assert gate.z_exponent == 0.1 + 0.3

    def test_from_zyz_angles_divides_by_pi(self):
        z0, y, z1 = 0.3, -0.7, 1.1
        expected = PhasedXZGate.from_zyz_exponents(
            z0=z0 / np.pi, y=y / np.pi, z1=z1 / np.pi
        )
        assert PhasedXZGate.from_zyz_angles(z0, y, z1) == expected

    @pytest.mark.parametrize('z0,y,z1', [(0.3, 0.4, 0.5), (-1.2, 0.8, 2.0), (0.0, 0.0, 0.0)])
    def test_from_zyz_matches_rz_ry_rz(self, z0, y, z1):
        q = cirq.LineQubit(0)
        gate = PhasedXZGate.from_zyz_angles(z0, y, z1)
        circuit = cirq.Circuit(
            [
                (cirq.Z ** (z0 / np.pi))(q),
                (cirq.Y ** (y / np.pi))(q),
                (cirq.Z ** (z1 / np.pi))(q),
            ]
        )
        assert_global_phase_close(cirq.unitary(circuit), cirq.unitary(gate))

    def test_from_zyz_angles_returns_gate(self):
        assert isinstance(PhasedXZGate.from_zyz_angles(0.1, 0.2, 0.3), PhasedXZGate)
        assert isinstance(PhasedXZGate.from_zyz_exponents(0.1, 0.2, 0.3), PhasedXZGate)


class TestFromMatrix:
    @pytest.mark.parametrize(
        'gate',
        [
            cirq.X,
            cirq.Y,
            cirq.Z,
            cirq.H,
            cirq.S,
            cirq.T,
            cirq.X**0.5,
            cirq.Y**0.25,
            cirq.Z**0.3,
            PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.9),
        ],
    )
    def test_round_trip_up_to_global_phase(self, gate):
        reconstructed = PhasedXZGate.from_matrix(cirq.unitary(gate))
        assert isinstance(reconstructed, PhasedXZGate)
        assert_global_phase_close(cirq.unitary(reconstructed), cirq.unitary(gate))

    def test_result_is_canonical(self):
        for x, z, a in GENERIC_TRIPLES:
            gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
            reconstructed = PhasedXZGate.from_matrix(cirq.unitary(gate))
            assert reconstructed == reconstructed._canonical()

    def test_identity_matrix(self):
        reconstructed = PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
        assert_global_phase_close(cirq.unitary(reconstructed), np.eye(2))

    def test_from_matrix_of_generic_is_equivalent(self):
        gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.9)
        reconstructed = PhasedXZGate.from_matrix(cirq.unitary(gate))
        assert cirq.approx_eq(reconstructed, gate, atol=1e-8)

    @pytest.mark.parametrize('x', [1.5, -0.5, 2.5])
    def test_from_matrix_canonicalizes_large_x(self, x):
        reconstructed = PhasedXZGate.from_matrix(cirq.unitary(cirq.X**x))
        assert_global_phase_close(cirq.unitary(reconstructed), cirq.unitary(cirq.X**x))
        assert reconstructed == reconstructed._canonical()


class TestWithZExponent:
    def test_changes_only_z(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        new = gate.with_z_exponent(0.75)
        assert isinstance(new, PhasedXZGate)
        assert new.x_exponent == 0.5
        assert new.axis_phase_exponent == 0.1
        assert new.z_exponent == 0.75
        # Original is untouched.
        assert gate.z_exponent == 0.25

    def test_equivalent_to_manual_construction(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert gate.with_z_exponent(-0.3) == PhasedXZGate(
            x_exponent=0.5, z_exponent=-0.3, axis_phase_exponent=0.1
        )

    def test_accepts_symbol(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        new = gate.with_z_exponent(t)
        assert new.z_exponent == t
        assert not new._has_unitary_()


# ---------------------------------------------------------------------------
# Power / inverse / phase
# ---------------------------------------------------------------------------


class TestPower:
    def test_power_one_returns_self(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert gate**1 is gate
        assert gate**1.0 is gate

    def test_power_minus_one_formula(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        inv = gate**-1
        assert inv == PhasedXZGate(
            x_exponent=-0.5,
            z_exponent=-0.25,
            axis_phase_exponent=0.25 + 0.1,
        )

    @pytest.mark.parametrize('x,z,a', GENERIC_TRIPLES)
    def test_power_minus_one_is_inverse(self, x, z, a):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        u = cirq.unitary(gate)
        np.testing.assert_allclose(cirq.unitary(gate**-1), u.conj().T, atol=1e-12)
        np.testing.assert_allclose(cirq.unitary(gate) @ cirq.unitary(gate**-1), np.eye(2), atol=1e-12)

    def test_power_minus_one_double_returns_original(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        # Round-trip through -1 is equal up to floating point noise in the axis phase.
        assert cirq.approx_eq((gate**-1) ** -1, gate, atol=1e-12)
        np.testing.assert_allclose(cirq.unitary((gate**-1) ** -1), cirq.unitary(gate), atol=1e-12)

    def test_unsupported_power_returns_not_implemented(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert gate.__pow__(2) is NotImplemented

    def test_unsupported_power_raises(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        with pytest.raises(TypeError):
            gate**2

    def test_cirq_pow_protocol(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert cirq.pow(gate, 1) is gate
        assert cirq.pow(gate, -1) == gate**-1

    def test_power_of_parameterized_gate_stays_parameterized(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.1)
        inverse = gate**-1
        assert inverse._is_parameterized_()
        assert inverse.x_exponent == -t
        assert inverse.z_exponent == -0.25


class TestPhaseBy:
    def test_phase_by_shifts_axis_phase(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        phased = gate._phase_by_(0.25, 0)
        assert phased == PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.6)

    def test_phase_by_zero_returns_equal_gate(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert gate._phase_by_(0.0, 0) == gate

    def test_phase_by_rejects_other_qubit_index(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        with pytest.raises(AssertionError):
            gate._phase_by_(0.25, 1)

    def test_phase_by_protocol(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert cirq.phase_by(gate, 0.25, 0) == gate._phase_by_(0.25, 0)


# ---------------------------------------------------------------------------
# Parameterization
# ---------------------------------------------------------------------------


class TestParameterization:
    def test_is_parameterized_numeric(self):
        gate = PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
        assert gate._is_parameterized_() is False
        assert not cirq.is_parameterized(gate)

    @pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
    def test_is_parameterized_symbolic(self, field):
        t = sympy.Symbol('t')
        kwargs = dict(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
        kwargs[field] = t
        gate = PhasedXZGate(**kwargs)
        assert gate._is_parameterized_() is True
        assert cirq.is_parameterized(gate)

    def test_parameter_names_union(self):
        t1, t2, t3 = sympy.symbols('t1 t2 t3')
        gate = PhasedXZGate(x_exponent=t1, z_exponent=t1 + t2, axis_phase_exponent=t3)
        assert gate._parameter_names_() == {'t1', 't2', 't3'}
        assert cirq.parameter_names(gate) == {'t1', 't2', 't3'}

    def test_parameter_names_empty_for_numeric(self):
        gate = PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
        assert gate._parameter_names_() == set()
        assert cirq.parameter_names(gate) == set()

    def test_parameterized_has_no_unitary(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.2, axis_phase_exponent=0.3)
        assert gate._has_unitary_() is False
        assert not cirq.has_unitary(gate)
        with pytest.raises(TypeError):
            cirq.unitary(gate)

    def test_resolve_scalar(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.1, axis_phase_exponent=0.2)
        resolved = cirq.resolve_parameters(gate, {'t': 0.5})
        assert resolved == PhasedXZGate(x_exponent=0.5, z_exponent=0.1, axis_phase_exponent=0.2)

    def test_resolve_converts_integral_types_to_float(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.1, axis_phase_exponent=0.2)
        for value in [1, np.int64(2), np.float64(0.5)]:
            resolved = gate._resolve_parameters_(cirq.ParamResolver({'t': value}), True)
            assert isinstance(resolved.x_exponent, float)
            assert resolved.x_exponent == float(value)

    @pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
    def test_resolve_complex_exponent_raises(self, field):
        t = sympy.Symbol('t')
        kwargs = dict(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
        kwargs[field] = t
        gate = PhasedXZGate(**kwargs)
        with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
            gate._resolve_parameters_(cirq.ParamResolver({'t': 1j}), False)

    def test_resolve_recursive(self):
        t, s = sympy.symbols('t s')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.1, axis_phase_exponent=0.2)
        resolved = gate._resolve_parameters_(cirq.ParamResolver({'t': s}), True)
        assert resolved.x_exponent == s
        assert resolved._is_parameterized_()

    def test_resolve_leaves_symbol_free_exponents(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.1, axis_phase_exponent=0.2)
        resolved = gate._resolve_parameters_(cirq.ParamResolver({}), False)
        assert resolved.z_exponent == 0.1
        assert resolved.axis_phase_exponent == 0.2
        assert resolved.x_exponent == t

    def test_resolve_all_three_exponents(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=t, axis_phase_exponent=t)
        resolved = gate._resolve_parameters_(cirq.ParamResolver({'t': 2}), False)
        assert not resolved._is_parameterized_()
        assert resolved == PhasedXZGate(x_exponent=2.0, z_exponent=2.0, axis_phase_exponent=2.0)
        assert all(
            isinstance(v, float)
            for v in (resolved.x_exponent, resolved.z_exponent, resolved.axis_phase_exponent)
        )

    def test_resolve_expression(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t * 2, z_exponent=0.1, axis_phase_exponent=0.2)
        resolved = cirq.resolve_parameters(gate, {'t': 0.25})
        assert resolved.x_exponent == pytest.approx(0.5)

    def test_resolved_gate_recovers_unitary(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.1)
        resolved = cirq.resolve_parameters(gate, {'t': 0.5})
        np.testing.assert_allclose(
            cirq.unitary(resolved), expected_unitary(0.5, 0.25, 0.1), atol=1e-12
        )


# ---------------------------------------------------------------------------
# Pauli expansion
# ---------------------------------------------------------------------------


class TestPauliExpansion:
    def test_keys(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        expansion = gate._pauli_expansion_()
        assert set(expansion) == {'I', 'X', 'Y', 'Z'}

    @pytest.mark.parametrize('x,z,a', GENERIC_TRIPLES)
    def test_reconstructs_unitary(self, x, z, a):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        expansion = cirq.pauli_expansion(gate)
        rebuilt = sum(expansion[p] * cirq.unitary(getattr(cirq, p)) for p in 'IXYZ')
        np.testing.assert_allclose(rebuilt, cirq.unitary(gate), atol=1e-12)

    def test_identity_gate_expansion(self):
        gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
        expansion = gate._pauli_expansion_()
        assert expansion['I'] == pytest.approx(1.0)
        assert expansion['X'] == pytest.approx(0.0)
        assert expansion['Y'] == pytest.approx(0.0)
        assert expansion['Z'] == pytest.approx(0.0)

    def test_pauli_expansion_formula(self):
        x, z, a = 0.37, -0.21, 0.9
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        expansion = gate._pauli_expansion_()
        x_angle = np.pi * x / 2
        z_angle = np.pi * z / 2
        axis_angle = np.pi * a
        phase = np.exp(1j * (x_angle + z_angle))
        assert expansion['I'] == pytest.approx(phase * np.cos(x_angle) * np.cos(z_angle))
        assert expansion['X'] == pytest.approx(
            -1j * phase * np.sin(x_angle) * np.cos(z_angle + axis_angle)
        )
        assert expansion['Y'] == pytest.approx(
            -1j * phase * np.sin(x_angle) * np.sin(z_angle + axis_angle)
        )
        assert expansion['Z'] == pytest.approx(
            -1j * phase * np.cos(x_angle) * np.sin(z_angle)
        )

    def test_x_gate_expansion_is_pure_x(self):
        gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
        expansion = gate._pauli_expansion_()
        assert set(expansion) <= {'I', 'X', 'Y', 'Z'}
        assert expansion['X'] == pytest.approx(1.0)
        assert expansion['I'] == pytest.approx(0.0, abs=1e-12)
        assert expansion['Y'] == pytest.approx(0.0, abs=1e-12)
        assert expansion['Z'] == pytest.approx(0.0, abs=1e-12)
        # The protocol drops the (numerically zero) identity component.
        assert set(cirq.pauli_expansion(gate)) == {'X'}

    def test_z_gate_expansion_is_pure_z(self):
        gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
        expansion = gate._pauli_expansion_()
        assert set(expansion) <= {'I', 'X', 'Y', 'Z'}
        assert expansion['Z'] == pytest.approx(1.0)
        assert expansion['I'] == pytest.approx(0.0, abs=1e-12)
        assert expansion['X'] == pytest.approx(0.0, abs=1e-12)
        assert expansion['Y'] == pytest.approx(0.0, abs=1e-12)
        assert set(cirq.pauli_expansion(gate)) == {'Z'}

    def test_parameterized_returns_not_implemented(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.2, axis_phase_exponent=0.3)
        assert gate._pauli_expansion_() is NotImplemented


# ---------------------------------------------------------------------------
# String / repr / diagram / json
# ---------------------------------------------------------------------------


class TestRepresentation:
    def test_str(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert str(gate) == 'PhXZ(a=0.1,x=0.5,z=0.25)'

    def test_circuit_diagram_info(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        info = cirq.circuit_diagram_info(gate)
        assert info.wire_symbols == ('PhXZ(a=0.1,x=0.5,z=0.25)',)

    def test_circuit_diagram_rendering(self):
        q = cirq.LineQubit(0)
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        diagram = str(cirq.Circuit([gate(q)]))
        assert 'PhXZ(a=0.1,x=0.5,z=0.25)' in diagram
        assert '0:' in diagram

    def test_repr_round_trip_numeric(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        expected = (
            'cirq.PhasedXZGate(axis_phase_exponent=0.1, '
            'x_exponent=0.5, z_exponent=0.25)'
        )
        assert repr(gate) == expected
        assert eval(repr(gate), {'cirq': cirq}) == gate

    def test_repr_round_trip_symbolic(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.1, axis_phase_exponent=0.2)
        assert 'sympy.Symbol' in repr(gate)
        assert eval(repr(gate), {'cirq': cirq, 'sympy': sympy}) == gate

    def test_json_dict_keys(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert gate._json_dict_() == {
            'axis_phase_exponent': 0.1,
            'x_exponent': 0.5,
            'z_exponent': 0.25,
        }

    def test_json_round_trip(self):
        for x, z, a in GENERIC_TRIPLES:
            gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
            restored = cirq.read_json(json_text=cirq.to_json(gate))
            assert restored == gate


# ---------------------------------------------------------------------------
# QASM
# ---------------------------------------------------------------------------


class TestQasm:
    def test_qasm_output(self):
        q = cirq.LineQubit(0)
        gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.9)
        output = cirq.qasm(cirq.Circuit([gate(q)]))
        assert 'u3(pi*0.37,pi*0.19,pi*1.6)' in output

    def test_qasm_gate_is_equivalent(self):
        q = cirq.LineQubit(0)
        gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.9)
        qasm_gate = cirq.circuits.qasm_output.QasmUGate(
            lmda=0.5 - gate.axis_phase_exponent,
            theta=gate.x_exponent,
            phi=gate.z_exponent + gate.axis_phase_exponent - 0.5,
        )
        assert_global_phase_close(
            cirq.unitary(qasm_gate), cirq.unitary(gate), atol=1e-8
        )


# ---------------------------------------------------------------------------
# Stabilizer / Clifford
# ---------------------------------------------------------------------------


class TestStabilizerEffect:
    @pytest.mark.parametrize(
        'x,z,a',
        [
            (0.0, 0.0, 0.0),  # I
            (1.0, 0.0, 0.0),  # X
            (0.0, 1.0, 0.0),  # Z
            (0.0, 0.5, 0.0),  # S
            (0.5, 0.0, 0.0),  # sqrt(X)
            (0.5, 0.0, 0.5),  # sqrt(Y)
            (0.5, 0.5, 0.0),
            (1.0, 0.0, 0.25),
        ],
    )
    def test_clifford_gates(self, x, z, a):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert gate._has_stabilizer_effect_() is True

    @pytest.mark.parametrize(
        'x,z,a',
        [
            (0.0, 0.25, 0.0),  # T
            (0.3, 0.0, 0.0),
            (0.5, 0.25, 0.0),
            (1.0, 0.0, 0.1),
        ],
    )
    def test_non_clifford_gates(self, x, z, a):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert gate._has_stabilizer_effect_() is False

    def test_parameterized_is_not_clifford(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
        assert gate._has_stabilizer_effect_() is False
        assert gate.canonical_clifford() is None

    def test_tolerance_accepts_small_deviation(self):
        gate = PhasedXZGate(
            x_exponent=0.5 + 1e-9, z_exponent=0.0, axis_phase_exponent=0.0
        )
        assert gate._has_stabilizer_effect_() is True

    def test_tolerance_rejects_large_deviation(self):
        gate = PhasedXZGate(
            x_exponent=0.5 + 1e-3, z_exponent=0.0, axis_phase_exponent=0.0
        )
        assert gate._has_stabilizer_effect_() is False

    def test_non_clifford_rounded_value(self):
        # Rounds to a Clifford on the x/z grid but the canonical grid point is absent.
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.0)
        assert gate._has_stabilizer_effect_() is False


class TestCanonicalClifford:
    def test_returns_self_when_already_canonical(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
        assert gate.canonical_clifford() is gate

    def test_returns_canonical_for_small_deviation(self):
        gate = PhasedXZGate(
            x_exponent=0.5 + 1e-9, z_exponent=0.0, axis_phase_exponent=0.0
        )
        canonical = gate.canonical_clifford()
        assert canonical is not gate
        assert canonical == PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)

    def test_canonicalizes_clifford_representation(self):
        # x < 0 flips into x > 0 with a shifted axis phase.
        gate = PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.5)
        canonical = gate.canonical_clifford()
        assert canonical is not gate
        assert canonical == PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.5)
        # The canonical gate is itself already canonical.
        assert canonical.canonical_clifford() is canonical

    def test_returns_none_for_non_clifford(self):
        gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
        assert gate.canonical_clifford() is None

    def test_returns_none_for_parameterized(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
        assert gate.canonical_clifford() is None

    def test_clifford_param_list_is_frozenset(self):
        params = pxz._clifford_as_phasedzx_params()
        assert isinstance(params, frozenset)
        assert len(params) == 28
        assert all(len(entry) == 3 for entry in params)

    def test_clifford_param_list_is_cached(self):
        assert (
            pxz._clifford_as_phasedzx_params() is pxz._clifford_as_phasedzx_params()
        )


# ---------------------------------------------------------------------------
# Value equality
# ---------------------------------------------------------------------------


class TestValueEquality:
    def test_equal_identical(self):
        g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert g1 == g2
        assert hash(g1) == hash(g2)

    def test_unequal_different_values(self):
        g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.2)
        assert g1 != g2
        assert g1 != object()

    def test_equal_after_canonicalization(self):
        gate = PhasedXZGate(x_exponent=1.5, z_exponent=0.5, axis_phase_exponent=0.2)
        assert gate == gate._canonical()

    def test_periodic_axis_phase(self):
        g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.5)
        g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=2.5)
        assert g1 == g2

    def test_periodic_canonical(self):
        g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        g2 = PhasedXZGate(x_exponent=0.5, z_exponent=2.25, axis_phase_exponent=0.1)
        assert g1 == g2

    @pytest.mark.parametrize('field', ['z_exponent', 'axis_phase_exponent'])
    def test_period_boundaries_negative_one_equals_one(self, field):
        kwargs = dict(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
        kwargs[field] = -1.0
        g1 = PhasedXZGate(**kwargs)
        kwargs[field] = 1.0
        g2 = PhasedXZGate(**kwargs)
        assert g1 == g2

    def test_usable_as_dict_key(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        lookup = {gate: 'value'}
        same = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        assert lookup[same] == 'value'
        assert len({gate, same}) == 1

    def test_value_equality_values_are_periodic(self):
        gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        values = gate._value_equality_values_()
        assert len(values) == 3
        assert all(isinstance(v, cirq.value.PeriodicValue) for v in values)

    def test_value_equality_values_raw_for_parameterized(self):
        t = sympy.Symbol('t')
        gate = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.1)
        values = gate._value_equality_values_()
        assert values == (t, 0.25, 0.1)

    def test_approximate_equality(self):
        g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        g2 = PhasedXZGate(x_exponent=0.5 + 1e-6, z_exponent=0.25, axis_phase_exponent=0.1)
        assert g1 != g2
        assert cirq.approx_eq(g1, g2, atol=1e-5)

    def test_approximate_equality_false_when_far(self):
        g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
        g2 = PhasedXZGate(x_exponent=0.6, z_exponent=0.25, axis_phase_exponent=0.1)
        assert not cirq.approx_eq(g1, g2, atol=1e-3)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


class TestModuleHelpers:
    @pytest.mark.parametrize(
        'x,z,a,expected',
        [
            (0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),
            (0.0, 0.7, 0.3, (0.0, 0.7, 0.0)),
            (1.5, 0.5, 0.2, (0.5, 0.5, 1.2)),
            (1.0, 0.5, 0.0, (1.0, 0.0, 0.25)),
            (2.0, 0.0, 0.0, (0.0, 0.0, 0.0)),
            (-0.5, 0.3, 0.1, (0.5, 0.3, 1.1)),
        ],
    )
    def test_canonical_xza_mod_2_explicit(self, x, z, a, expected):
        result = pxz._canonical_xza_mod_2(x, z, a)
        assert result[0] == pytest.approx(expected[0], abs=1e-12)
        assert result[1] == pytest.approx(expected[1], abs=1e-12)
        assert result[2] == pytest.approx(expected[2], abs=1e-12)

    @pytest.mark.parametrize('x,z,a', GENERIC_TRIPLES)
    def test_canonical_xza_mod_2_consistent_with_canonical(self, x, z, a):
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        canonical = gate._canonical()
        helper = pxz._canonical_xza_mod_2(x, z, a)
        assert helper[0] == pytest.approx(canonical.x_exponent, abs=1e-9)
        assert helper[1] == pytest.approx(canonical.z_exponent % 2, abs=1e-9)
        assert helper[2] == pytest.approx(canonical.axis_phase_exponent % 2, abs=1e-9)

    def test_canonical_xza_mod_2_returns_tuple(self):
        result = pxz._canonical_xza_mod_2(0.5, 0.25, 0.1)
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_all_clifford_params_are_canonical(self):
        for x, z, a in pxz._clifford_as_phasedzx_params():
            assert pxz._canonical_xza_mod_2(x, z, a) == (x, z, a)
