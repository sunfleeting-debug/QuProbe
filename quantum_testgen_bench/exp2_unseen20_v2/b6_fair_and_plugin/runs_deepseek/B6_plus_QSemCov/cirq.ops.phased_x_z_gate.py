from __future__ import annotations

# === Segment 0 ===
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

# === Segment 1 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r1_pauli_expansion_all_keys_exact_values_s1_1():
    """Exercise EVERY key of _pauli_expansion_ and assert exact complex values."""
    x = 0.37
    z = 0.73
    a = 0.29
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = g._pauli_expansion_()
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    ref_I = phase * cx * np.cos(z_angle)
    ref_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    ref_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    ref_Z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(expansion['I'], ref_I, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expansion['X'], ref_X, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expansion['Y'], ref_Y, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expansion['Z'], ref_Z, rtol=1e-12, atol=1e-12)
    for k in ('I', 'X', 'Y', 'Z'):
        assert abs(expansion[k]) > 0.001, f'key {k} collapsed to ~0'
    assert abs(np.imag(expansion['X'])) > 0.001
    assert abs(np.imag(expansion['Y'])) > 0.001
    assert abs(np.imag(expansion['Z'])) > 0.001

def test_qsc_r1_pauli_expansion_reconstructs_unitary_s1_2():
    """The Pauli expansion must reconstruct the exact unitary matrix."""
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = g._pauli_expansion_()
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    recon = expansion['I'] * I + expansion['X'] * X + expansion['Y'] * Y + expansion['Z'] * Z
    u = cirq.unitary(g)
    np.testing.assert_allclose(recon, u, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_expansion_keys_individual_phase_sensitivity_s1_3():
    """Each key must respond to its own parameter with a distinct complex phase."""
    g0 = PhasedXZGate(x_exponent=0.4, z_exponent=0.6, axis_phase_exponent=0.0)
    g1 = PhasedXZGate(x_exponent=0.4, z_exponent=0.6, axis_phase_exponent=0.3)
    e0 = g0._pauli_expansion_()
    e1 = g1._pauli_expansion_()
    np.testing.assert_allclose(e0['I'], e1['I'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e0['Z'], e1['Z'], rtol=1e-12, atol=1e-12)
    assert abs(e0['X'] - e1['X']) > 0.001
    assert abs(e0['Y'] - e1['Y']) > 0.001
    g2 = PhasedXZGate(x_exponent=0.4, z_exponent=0.9, axis_phase_exponent=0.0)
    e2 = g2._pauli_expansion_()
    assert abs(e0['I'] - e2['I']) > 0.001
    assert abs(e0['Z'] - e2['Z']) > 0.001

def test_qsc_r1_pauli_expansion_parameterized_returns_notimplemented_s1_4():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.1)
    assert g._pauli_expansion_() is NotImplemented

def test_qsc_r1_unitary_exact_matrix_phase_rich_s1_5():
    """_unitary_ must produce the exact complex matrix for non-Clifford params."""
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(g)
    cpxh = 1j ** x
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]], dtype=complex)
    np.testing.assert_allclose(u, ref, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(u[0, 0])) > 0.001
    assert abs(np.imag(u[0, 1])) > 0.001
    assert abs(np.imag(u[1, 0])) > 0.001
    assert abs(np.imag(u[1, 1])) > 0.001
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r1_unitary_half_integer_x_branch_s1_6():
    """Exercise the x % 1 == 0.5 special branch of _unitary_."""
    for x in (0.5, 1.5, 2.5, -0.5):
        g = PhasedXZGate(x_exponent=x, z_exponent=0.3, axis_phase_exponent=0.2)
        u = cirq.unitary(g)
        ucx = 0.5 + 0.5j * (-1) ** int(np.floor(x))
        usx = ucx.conjugate()
        a, z = (0.2, 0.3)
        ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]], dtype=complex)
        np.testing.assert_allclose(u, ref, rtol=1e-12, atol=1e-12)

def test_qsc_r1_unitary_parameterized_returns_none_s1_7():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.1)
    assert g._unitary_() is None
    assert not g._has_unitary_()

def test_qsc_r1_decompose_matches_unitary_s1_8():
    """Decomposition Z^-a X^x Z^(a+z) must reproduce the gate unitary."""
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g._decompose_([q]))
    u_dec = cirq.unitary(circuit)
    u_gate = cirq.unitary(g)
    overlap = abs(np.trace(u_gate.conj().T @ u_dec)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r1_pow_inverse_roundtrip_s1_9():
    """g ** -1 must be the exact inverse of g (up to global phase)."""
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    g_inv = g ** (-1)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(u @ u_inv, np.eye(2), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(u_inv @ u, np.eye(2), rtol=1e-09, atol=1e-09)
    assert g ** 1 is g
    assert g.__pow__(0.5) is NotImplemented

def test_qsc_r1_from_matrix_roundtrip_s1_10():
    """from_matrix must invert the unitary up to global phase."""
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(g)
    g2 = PhasedXZGate.from_matrix(u)
    u2 = cirq.unitary(g2)
    overlap = abs(np.trace(u.conj().T @ u2)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r1_from_zyz_angles_and_exponents_s1_11():
    z0, y, z1 = (0.3, 0.7, 0.4)
    g = PhasedXZGate.from_zyz_angles(z0 * np.pi, y * np.pi, z1 * np.pi)
    g2 = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    np.testing.assert_allclose(cirq.unitary(g), cirq.unitary(g2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g.axis_phase_exponent, -z0 + 0.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g.x_exponent, y, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g.z_exponent, z0 + z1, rtol=1e-12, atol=1e-12)

def test_qsc_r1_canonical_normalization_s1_12():
    """_canonical must normalize exponents into canonical ranges."""
    g = PhasedXZGate(x_exponent=-0.4, z_exponent=0.3, axis_phase_exponent=0.1)
    c = g._canonical()
    assert 0 <= c.x_exponent <= 1.0
    g0 = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)
    c0 = g0._canonical()
    assert c0.axis_phase_exponent == 0
    g1 = PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    c1 = g1._canonical()
    assert c1.z_exponent == 0.0
    np.testing.assert_allclose(c1.axis_phase_exponent, 0.25, rtol=1e-12, atol=1e-12)

def test_qsc_r1_canonical_preserves_unitary_s1_13():
    """Canonicalization must preserve the unitary up to global phase."""
    for x, z, a in [(0.37, 0.73, 0.29), (-0.4, 0.3, 0.1), (2.3, -1.7, 0.9), (1.0, 0.5, 0.0)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = g._canonical()
        u, uc = (cirq.unitary(g), cirq.unitary(c))
        overlap = abs(np.trace(u.conj().T @ uc)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r1_parameterized_equality_and_names_s1_14():
    x = sympy.Symbol('x')
    y = sympy.Symbol('y')
    g = PhasedXZGate(x_exponent=x, z_exponent=y, axis_phase_exponent=0.1)
    assert g._is_parameterized_()
    assert g._parameter_names_() == {'x', 'y'}
    g2 = PhasedXZGate(x_exponent=x, z_exponent=y, axis_phase_exponent=0.1)
    assert g == g2

def test_qsc_r1_resolve_parameters_exact_s1_15():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolved = cirq.resolve_parameters(g, {'x': 0.37, 'z': 0.73, 'a': 0.29})
    assert isinstance(resolved, PhasedXZGate)
    np.testing.assert_allclose(resolved.x_exponent, 0.37, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.73, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.29, rtol=1e-12, atol=1e-12)

def test_qsc_r1_resolve_parameters_complex_raises_s1_16():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.1)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'x': 1 + 2j})

def test_qsc_r1_phase_by_shifts_axis_phase_s1_17():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    phased = g._phase_by_(0.1, 0)
    np.testing.assert_allclose(phased.axis_phase_exponent, 0.29 + 0.1 * 2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(phased.x_exponent, 0.37, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(phased.z_exponent, 0.73, rtol=1e-12, atol=1e-12)

def test_qsc_r1_with_z_exponent_s1_18():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    g2 = g.with_z_exponent(0.11)
    np.testing.assert_allclose(g2.z_exponent, 0.11, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g2.x_exponent, 0.37, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g2.axis_phase_exponent, 0.29, rtol=1e-12, atol=1e-12)

def test_qsc_r1_num_qubits_and_diagram_s1_19():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert g._num_qubits_() == 1
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols[0].startswith('PhXZ(')
    assert 'a=0.29' in info.wire_symbols[0]
    assert 'x=0.37' in info.wire_symbols[0]
    assert 'z=0.73' in info.wire_symbols[0]
    assert str(g) == info.wire_symbols[0]

def test_qsc_r1_repr_roundtrip_s1_20():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    r = repr(g)
    assert 'cirq.PhasedXZGate(' in r
    g2 = eval(r, {'cirq': cirq})
    assert g == g2

def test_qsc_r1_json_roundtrip_s1_21():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.37
    assert d['z_exponent'] == 0.73
    assert d['axis_phase_exponent'] == 0.29

def test_qsc_r1_stabilizer_effect_and_canonical_clifford_s1_22():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert not g._has_stabilizer_effect_()
    assert g.canonical_clifford() is None
    gc = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gc._has_stabilizer_effect_()
    cc = gc.canonical_clifford()
    assert cc is not None
    assert cc == gc
    x = sympy.Symbol('x')
    gp = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not gp._has_stabilizer_effect_()

def test_qsc_r1_canonical_xza_mod_2_s1_23():
    x, z, a = pxz._canonical_xza_mod_2(-0.4, 0.3, 0.1)
    assert 0 <= x <= 1.0
    x, z, a = pxz._canonical_xza_mod_2(0.0, 0.3, 0.7)
    assert a == 0
    x, z, a = pxz._canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert z == 0
    np.testing.assert_allclose(a, 0.25, rtol=1e-12, atol=1e-12)

def test_qsc_r1_clifford_params_cache_s1_24():
    params = pxz._clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params
    assert pxz._clifford_as_phasedzx_params() is params

def test_qsc_r1_pauli_expansion_identity_gate_s1_25():
    """Identity gate: only I key nonzero, exact value 1."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    e = g._pauli_expansion_()
    np.testing.assert_allclose(e['I'], 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e['X'], 0.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e['Y'], 0.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e['Z'], 0.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_pauli_expansion_z_gate_s1_26():
    """Pure Z rotation: I and Z keys nonzero, X and Y zero."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    e = g._pauli_expansion_()
    assert abs(e['I']) > 0.001
    assert abs(e['Z']) > 0.001
    np.testing.assert_allclose(e['X'], 0.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e['Y'], 0.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_pauli_expansion_x_gate_s1_27():
    """Pure X rotation: I and X keys nonzero, Y and Z zero."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    e = g._pauli_expansion_()
    assert abs(e['I']) > 0.001
    assert abs(e['X']) > 0.001
    np.testing.assert_allclose(e['Y'], 0.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e['Z'], 0.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_pauli_expansion_y_gate_s1_28():
    """Axis phase pi/2 with x rotation: Y key nonzero."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.5)
    e = g._pauli_expansion_()
    assert abs(e['Y']) > 0.001
    np.testing.assert_allclose(e['X'], 0.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_pauli_expansion_adjoint_equivariance_s1_29():
    """Pauli expansion of g**-1 relates to that of g via adjoint."""
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    g_inv = g ** (-1)
    e = g._pauli_expansion_()
    e_inv = g_inv._pauli_expansion_()
    for k in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(e_inv[k], np.conj(e[k]), rtol=1e-09, atol=1e-09)

# === Segment 2 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r1_qasm_output_s2_1():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(g, args=cirq.QasmArgs(qubit_id_map={q: 'q[0]'}), qubits=(q,))
    assert 'u3' in qasm.lower() or 'u(' in qasm.lower()

def test_qsc_tds_pauli_expansion_all_keys_s2_2():
    """Exercise every key of the Pauli expansion lookup table with exact semantics."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    expansion = g._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'missing Pauli key {key!r}'
        coeff = expansion[key]
        assert np.iscomplexobj(np.asarray(coeff)) or np.isrealobj(np.asarray(coeff))
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    expected = cirq.unitary(g)
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-06, atol=1e-07)
    for key in ('I', 'X', 'Y', 'Z'):
        expected_coeff = np.trace(paulis[key].conj().T @ expected) / 2.0
        np.testing.assert_allclose(complex(expansion[key]), complex(expected_coeff), rtol=1e-06, atol=1e-07)
    assert abs(complex(expansion['X'])) + abs(complex(expansion['Y'])) + abs(complex(expansion['Z'])) > 1e-06

# === Segment 3 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz
from cirq.ops.phased_x_z_gate import PhasedXZGate
_PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _pauli_expansion_matrix(expansion):
    """Reconstruct the 2x2 matrix from a LinearDict pauli expansion."""
    m = np.zeros((2, 2), dtype=complex)
    for key, coeff in expansion.items():
        m = m + complex(coeff) * _PAULIS[key]
    return m

def test_qsc_r2_pauli_expansion_all_keys_exact_values_s3_1():
    """Exercise every key I, X, Y, Z of _pauli_expansion_ with exact values."""
    x = 0.37
    z = 0.73
    a = 0.29
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = gate._pauli_expansion_()
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    ref = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(complex(expansion[key]), complex(ref[key]), rtol=1e-09, atol=1e-12)
    u = cirq.unitary(gate)
    np.testing.assert_allclose(_pauli_expansion_matrix(expansion), u, rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_expansion_keys_are_nonzero_generic_s3_2():
    """Each of I, X, Y, Z must be individually non-trivial for generic input."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    expansion = gate._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert abs(complex(expansion[key])) > 1e-06, f'key {key} collapsed to zero'

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s3_3():
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r2_unitary_matches_zyz_decomposition_s3_4():
    """_unitary_ must equal the Z^-a X^x Z^(a+z) circuit unitary."""
    x, z, a = (0.37, 0.73, 0.29)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(gate)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q) ** (-a), cirq.X(q) ** x, cirq.Z(q) ** (a + z))
    u_ref = cirq.unitary(circuit)
    np.testing.assert_allclose(u, u_ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_unitary_half_turn_branch_s3_5():
    """Exercise the x % 1 == 0.5 special branch in _unitary_."""
    x, z, a = (0.5, 0.3, 0.2)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(gate)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q) ** (-a), cirq.X(q) ** x, cirq.Z(q) ** (a + z))
    np.testing.assert_allclose(u, cirq.unitary(circuit), rtol=1e-09, atol=1e-12)
    ucx = 0.5 + 0.5j * (-1) ** math.floor(x)
    usx = ucx.conjugate()
    expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(u, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_unitary_is_unitary_and_det_phase_s3_6():
    """Unitary must be unitary; determinant must be a pure phase."""
    for x, z, a in [(0.37, 0.73, 0.29), (1.0, 0.0, 0.25), (0.5, 0.5, 0.5)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        u = cirq.unitary(gate)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)
        det = np.linalg.det(u)
        assert abs(abs(det) - 1.0) < 1e-09

def test_qsc_r2_unitary_parameterized_returns_none_s3_7():
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert gate._unitary_() is None
    assert gate._has_unitary_() is False

def test_qsc_r2_pow_minus_one_inverts_unitary_s3_8():
    x, z, a = (0.37, 0.73, 0.29)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    inv = gate ** (-1)
    u = cirq.unitary(gate)
    u_inv = cirq.unitary(inv)
    np.testing.assert_allclose(u_inv @ u, np.eye(2), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(u @ u_inv, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pow_one_returns_self_s3_9():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert gate ** 1 is gate

def test_qsc_r2_from_matrix_round_trip_s3_10():
    x, z, a = (0.37, 0.73, 0.29)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(gate)
    recovered = PhasedXZGate.from_matrix(u)
    u_rec = cirq.unitary(recovered)
    overlap = abs(np.trace(u_rec.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_from_zyz_angles_round_trip_s3_11():
    z0, y, z1 = (0.3, 0.7, 0.4)
    gate = PhasedXZGate.from_zyz_angles(z0, y, z1)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q) ** (z0 / np.pi), cirq.Y(q) ** (y / np.pi), cirq.Z(q) ** (z1 / np.pi))
    u_ref = cirq.unitary(circuit)
    u = cirq.unitary(gate)
    overlap = abs(np.trace(u_ref.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_canonical_preserves_unitary_s3_12():
    for x, z, a in [(0.37, 0.73, 0.29), (-0.5, 1.5, 0.25), (2.5, -0.3, 1.7)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        canon = gate._canonical()
        u = cirq.unitary(gate)
        u_c = cirq.unitary(canon)
        overlap = abs(np.trace(u_c.conj().T @ u)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_canonical_x_zero_axis_irrelevant_s3_13():
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.7)
    canon = gate._canonical()
    assert canon.x_exponent == 0.0
    assert canon.axis_phase_exponent == 0.0

def test_qsc_r2_canonical_x_one_absorbs_z_s3_14():
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    canon = gate._canonical()
    assert canon.x_exponent == 1.0
    assert canon.z_exponent == 0.0

def test_qsc_r2_value_equality_parameterized_uses_raw_s3_15():
    g1 = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    g2 = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert g1 == g2
    g3 = PhasedXZGate(x_exponent=sympy.Symbol('y'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert g1 != g3

def test_qsc_r2_parameter_names_and_resolution_s3_16():
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    assert gate._parameter_names_() == {'x', 'z', 'a'}
    assert gate._is_parameterized_() is True
    resolved = cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 0.37, 'z': 0.73, 'a': 0.29}))
    assert resolved._is_parameterized_() is False
    np.testing.assert_allclose(resolved.x_exponent, 0.37)
    np.testing.assert_allclose(resolved.z_exponent, 0.73)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.29)

def test_qsc_r2_resolve_complex_exponent_raises_s3_17():
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 1j}))

def test_qsc_r2_phase_by_shifts_axis_phase_s3_18():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    phased = gate._phase_by_(0.1, 0)
    np.testing.assert_allclose(phased.x_exponent, 0.37)
    np.testing.assert_allclose(phased.z_exponent, 0.73)
    np.testing.assert_allclose(phased.axis_phase_exponent, 0.29 + 0.2)

def test_qsc_r2_decompose_matches_unitary_s3_19():
    x, z, a = (0.37, 0.73, 0.29)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    q = cirq.LineQubit(0)
    ops_list = list(gate._decompose_([q]))
    circuit = cirq.Circuit(ops_list)
    u = cirq.unitary(gate)
    u_dec = cirq.unitary(circuit)
    overlap = abs(np.trace(u_dec.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_stabilizer_effect_clifford_s3_20():
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True
    canon = gate.canonical_clifford()
    assert canon is not None
    np.testing.assert_allclose(canon.x_exponent, 1.0)
    np.testing.assert_allclose(canon.z_exponent, 0.0)
    np.testing.assert_allclose(canon.axis_phase_exponent, 0.0)

def test_qsc_r2_stabilizer_effect_non_clifford_s3_21():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert gate._has_stabilizer_effect_() is False
    assert gate.canonical_clifford() is None

def test_qsc_r2_stabilizer_effect_parameterized_false_s3_22():
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is False

def test_qsc_r2_diagram_and_str_s3_23():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    info = cirq.circuit_diagram_info(gate)
    assert 'PhXZ' in info.wire_symbols[0]
    assert str(gate) == info.wire_symbols[0]

def test_qsc_r2_repr_round_trip_s3_24():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    r = repr(gate)
    assert 'PhasedXZGate' in r
    recovered = eval(r, {'cirq': cirq})
    assert recovered == gate

def test_qsc_r2_json_round_trip_s3_25():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    d = gate._json_dict_()
    assert set(d.keys()) == {'axis_phase_exponent', 'x_exponent', 'z_exponent'}
    np.testing.assert_allclose(d['x_exponent'], 0.37)
    np.testing.assert_allclose(d['z_exponent'], 0.73)
    np.testing.assert_allclose(d['axis_phase_exponent'], 0.29)

def test_qsc_r2_with_z_exponent_s3_26():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    new_gate = gate.with_z_exponent(1.1)
    np.testing.assert_allclose(new_gate.x_exponent, 0.37)
    np.testing.assert_allclose(new_gate.z_exponent, 1.1)
    np.testing.assert_allclose(new_gate.axis_phase_exponent, 0.29)

def test_qsc_r2_num_qubits_s3_27():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert gate._num_qubits_() == 1

def test_qsc_r2_canonical_xza_mod_2_s3_28():
    x, z, a = pxz._canonical_xza_mod_2(-0.5, 0.3, 0.2)
    assert 0 <= x <= 1
    x, z, a = pxz._canonical_xza_mod_2(0.0, 0.3, 0.7)
    assert x == 0.0
    assert a == 0.0
    x, z, a = pxz._canonical_xza_mod_2(1.5, 0.3, 0.2)
    assert x == 0.5
    x, z, a = pxz._canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0
    assert z == 0.0

def test_qsc_r2_clifford_params_cache_s3_29():
    params = pxz._clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params
    assert pxz._clifford_as_phasedzx_params() is params

# === Segment 4 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import phased_x_z_gate as pxz
from cirq.ops.phased_x_z_gate import PhasedXZGate
_PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _pauli_expansion_matrix_s4(expansion):
    """Reconstruct the 2x2 matrix from a LinearDict pauli expansion."""
    m = np.zeros((2, 2), dtype=complex)
    for key, coeff in expansion.items():
        m = m + complex(coeff) * _PAULIS[key]
    return m

def test_qsc_r2_qasm_matches_ugate_s4_1():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    qasm = cirq.qasm(gate, args=args, qubits=(q,))
    assert 'u3' in qasm or 'U' in qasm

def test_qsc_r2_pauli_expansion_all_keys_exact_s4_2():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    expansion = cirq.pauli_expansion(gate)
    expected = cirq.unitary(gate)
    for key, P in _PAULIS.items():
        coeff = complex(expansion.get(key, 0))
        expected_coeff = 0.5 * np.trace(P @ expected)
        np.testing.assert_allclose(coeff, expected_coeff, rtol=1e-06, atol=1e-07)
    reconstructed = _pauli_expansion_matrix_s4(expansion)
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-06, atol=1e-07)
