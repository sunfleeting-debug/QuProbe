"""Deterministic pytest suite for cirq.ops.phased_x_z_gate.PhasedXZGate."""

import numpy as np
import pytest
import sympy

import cirq
from cirq.ops import phased_x_z_gate as pxz
from cirq.ops.phased_x_z_gate import (
    PhasedXZGate,
    _canonical_xza_mod_2,
    _clifford_as_phasedzx_params,
)

Q = cirq.LineQubit(0)
RNG = np.random.default_rng(12345)


def _gate(x, z, a):
    return PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)


# ---------------------------------------------------------------------------
# Module wiring / construction / properties
# ---------------------------------------------------------------------------
def test_module_symbol_matches_cirq():
    assert cirq.PhasedXZGate is PhasedXZGate
    assert pxz.PhasedXZGate is PhasedXZGate


def test_constructor_and_properties():
    g = _gate(0.5, 0.25, -0.75)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == -0.75
    assert g.num_qubits() == 1
    assert g._num_qubits_() == 1


def test_constructor_is_keyword_only():
    with pytest.raises(TypeError):
        PhasedXZGate(0.5, 0.25, -0.75)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Unitary: closed form, branch coverage, structural invariants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    'x,z,a',
    [
        (0.25, 0.3, 0.15),
        (0.5, 0.0, 0.0),
        (1.5, -0.5, 0.25),
        (-0.5, 0.75, -1.25),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.5),
        (3.0, 2.0, -3.0),
    ],
)
def test_unitary_matches_closed_form(x, z, a):
    g = _gate(x, z, a)
    u = cirq.unitary(g)
    cpx = 1j**x
    expected = np.array(
        [
            [cpx * cpx.real, -1j * cpx * cpx.imag * 1j ** (-2 * a)],
            [
                -1j * cpx * cpx.imag * 1j ** (2 * (z + a)),
                cpx * cpx.real * 1j ** (2 * z),
            ],
        ]
    )
    np.testing.assert_allclose(u, expected, atol=1e-12)
    # A unitary matrix must satisfy U U^dagger = I.
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-9)


def test_unitary_half_integer_branch_is_exact_at_half():
    g = _gate(0.5, 0.0, 0.0)
    u = cirq.unitary(g)
    expected = np.array(
        [[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]], dtype=complex
    )
    np.testing.assert_allclose(u, expected, atol=1e-12)


def test_has_unitary_and_parameterized_paths():
    assert cirq.has_unitary(_gate(0.5, 0.25, 0.0))
    assert _gate(0.5, 0.25, 0.0)._has_unitary_() is True

    p = _gate(sympy.Symbol('x'), 0.0, 0.0)
    assert p._is_parameterized_()
    assert p._has_unitary_() is False
    assert p._unitary_() is None
    assert cirq.has_unitary(p) is False


def test_random_gates_are_unitary_and_matrix_roundtrip():
    for _ in range(8):
        x, z, a = RNG.uniform(-2.0, 2.0, size=3)
        g = _gate(float(x), float(z), float(a))
        u = cirq.unitary(g)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-9)
        recovered = PhasedXZGate.from_matrix(u)
        assert not recovered._is_parameterized_()
        cirq.testing.assert_allclose_up_to_global_phase(
            cirq.unitary(recovered), u, atol=1e-8
        )


def test_from_matrix_identity_and_known_gate():
    ident = PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
    cirq.testing.assert_allclose_up_to_global_phase(
        cirq.unitary(ident), np.eye(2), atol=1e-8
    )
    sqrt_x = _gate(0.5, 0.0, 0.0)
    recovered = PhasedXZGate.from_matrix(cirq.unitary(sqrt_x))
    cirq.testing.assert_allclose_up_to_global_phase(
        cirq.unitary(recovered), cirq.unitary(sqrt_x), atol=1e-8
    )


# ---------------------------------------------------------------------------
# ZYZ constructors
# ---------------------------------------------------------------------------
def test_from_zyz_angles_matches_rz_ry_rz():
    z0, y, z1 = 0.3, 0.7, -0.2
    g = PhasedXZGate.from_zyz_angles(z0, y, z1)
    # Circuit time order is Rz(z0) then Ry(y) then Rz(z1).
    expected = cirq.unitary(
        cirq.Circuit(cirq.rz(z0)(Q), cirq.ry(y)(Q), cirq.rz(z1)(Q))
    )
    cirq.testing.assert_allclose_up_to_global_phase(cirq.unitary(g), expected, atol=1e-8)


def test_from_zyz_exponents_mapping():
    g = PhasedXZGate.from_zyz_exponents(0.3, 0.7, -0.2)
    assert g.axis_phase_exponent == pytest.approx(-0.3 + 0.5)
    assert g.x_exponent == pytest.approx(0.7)
    assert g.z_exponent == pytest.approx(0.1)
    assert PhasedXZGate.from_zyz_exponents(0.0, 0.0, 0.0) == _gate(0.0, 0.0, 0.5)


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------
def test_canonicalize_negative_x():
    c = _gate(-0.5, 0.0, 0.0)._canonical()
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == (0.5, 0, 1)


def test_canonicalize_x_zero_clears_axis_phase():
    c = _gate(0.0, 0.3, 0.7)._canonical()
    assert c.x_exponent == 0
    assert c.axis_phase_exponent == 0


def test_canonicalize_x_greater_than_one():
    c = _gate(1.5, 0.0, 0.0)._canonical()
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == (0.5, 0, 1)


def test_canonicalize_half_turn_folds_z_into_axis_phase():
    c = _gate(1.0, 0.5, 0.0)._canonical()
    assert (c.x_exponent, c.z_exponent, c.axis_phase_exponent) == (1, 0, 0.25)


def test_canonicalize_z_and_axis_phase_ranges():
    c = _gate(0.5, 1.5, 1.5)._canonical()
    assert c.z_exponent == pytest.approx(-0.5)
    assert c.axis_phase_exponent == pytest.approx(-0.5)


def test_canonicalize_twice_is_idempotent():
    for x, z, a in [(0.3, 0.7, -0.2), (-0.9, 1.4, 2.3), (1.0, 0.4, 0.1)]:
        once = _gate(x, z, a)._canonical()
        twice = once._canonical()
        assert once == twice
        np.testing.assert_allclose(cirq.unitary(once), cirq.unitary(twice), atol=1e-9)


def test_canonicalize_leaves_sympy_alone():
    sx, sz, sa = sympy.symbols('x z a')
    c = _gate(sx, sz, sa)._canonical()
    assert c.x_exponent is sx
    assert c.z_exponent is sz
    assert c.axis_phase_exponent is sa


# ---------------------------------------------------------------------------
# Value equality / hashing
# ---------------------------------------------------------------------------
def test_value_equality_mod_2():
    assert _gate(0.5, 0.0, 0.0) == _gate(0.5, 2.0, 0.0)
    assert hash(_gate(0.5, 0.0, 0.0)) == hash(_gate(0.5, 2.0, 0.0))
    assert _gate(0.5, 0.0, 0.0) != _gate(0.6, 0.0, 0.0)
    assert _gate(0.5, 0.0, 0.0) != _gate(0.5, 1.0, 0.0)


def test_value_equality_parameterized_uses_raw_exponents():
    sx = sympy.Symbol('x')
    assert _gate(sx, 0, 0) == _gate(sx, 0, 0)
    assert _gate(sx, 0, 0) != _gate(sympy.Symbol('y'), 0, 0)


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------
def test_decompose_structure():
    g = _gate(0.5, 0.25, 0.75)
    decomposed = list(g._decompose_([Q]))
    assert len(decomposed) == 3
    assert isinstance(decomposed[0].gate, cirq.ZPowGate)
    assert decomposed[0].gate.exponent == pytest.approx(-0.75)
    assert isinstance(decomposed[1].gate, cirq.XPowGate)
    assert decomposed[1].gate.exponent == pytest.approx(0.5)
    assert isinstance(decomposed[2].gate, cirq.ZPowGate)
    assert decomposed[2].gate.exponent == pytest.approx(1.0)


def test_decompose_circuit_matches_gate():
    g = _gate(0.5, 0.25, 0.75)
    circuit = cirq.Circuit(g._decompose_([Q]))
    cirq.testing.assert_allclose_up_to_global_phase(
        cirq.unitary(circuit), cirq.unitary(g), atol=1e-9
    )


# ---------------------------------------------------------------------------
# with_z_exponent / power / phase_by
# ---------------------------------------------------------------------------
def test_with_z_exponent():
    g = _gate(0.5, 0.25, 0.75)
    g2 = g.with_z_exponent(1.5)
    assert g2.z_exponent == 1.5
    assert g2.x_exponent == g.x_exponent
    assert g2.axis_phase_exponent == g.axis_phase_exponent
    assert g.with_z_exponent(0.25) == g


def test_pow():
    g = _gate(0.5, 0.25, 0.75)
    assert g**1 is g
    inv = g**-1
    assert isinstance(inv, PhasedXZGate)
    assert inv.x_exponent == -0.5
    assert inv.z_exponent == -0.25
    assert inv.axis_phase_exponent == pytest.approx(1.0)
    np.testing.assert_allclose(cirq.unitary(g) @ cirq.unitary(inv), np.eye(2), atol=1e-9)


def test_pow_unsupported_exponents():
    g = _gate(0.5, 0.25, 0.75)
    assert g.__pow__(2) is NotImplemented
    assert g.__pow__(0.5) is NotImplemented
    with pytest.raises(TypeError):
        g**2


def test_phase_by_shifts_axis_phase():
    g = _gate(0.5, 0.25, 0.75)
    p = g._phase_by_(0.25, 0)
    assert p.x_exponent == 0.5
    assert p.z_exponent == 0.25
    assert p.axis_phase_exponent == pytest.approx(1.25)
    p2 = cirq.phase_by(g, 0.25, 0)
    assert p2 == p


def test_phase_by_rejects_nonzero_qubit_index():
    g = _gate(0.5, 0.25, 0.75)
    with pytest.raises(AssertionError):
        g._phase_by_(0.1, 1)


# ---------------------------------------------------------------------------
# Parameterization
# ---------------------------------------------------------------------------
def test_is_parameterized_and_names():
    x, z, a = sympy.symbols('x z a')
    assert not _gate(0.5, 0.25, 0.75)._is_parameterized_()
    assert _gate(x, 0, 0)._parameter_names_() == {'x'}
    assert _gate(0, z, a)._parameter_names_() == {'z', 'a'}
    assert _gate(x, z, a)._parameter_names_() == {'x', 'z', 'a'}


def test_resolve_parameters():
    x = sympy.Symbol('x')
    g = _gate(x, 0.25, 0.5)
    resolved = cirq.resolve_parameters(g, {'x': 0.75})
    assert resolved == _gate(0.75, 0.25, 0.5)
    assert not resolved._is_parameterized_()
    # ints are coerced to float exponents
    as_int = cirq.resolve_parameters(g, {'x': 1})
    assert as_int.x_exponent == 1.0
    assert isinstance(as_int.x_exponent, float)


@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_resolve_parameters_rejects_complex(field):
    x = sympy.Symbol('x')
    kwargs = dict(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    kwargs[field] = x
    g = PhasedXZGate(**kwargs)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'x': 1j})


def test_resolve_parameters_recursive():
    x, y = sympy.symbols('x y')
    g = _gate(x, 0.0, 0.0)
    resolved = cirq.resolve_parameters(g, {'x': 2 * y, 'y': 0.25}, recursive=True)
    assert resolved.x_exponent == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Pauli expansion
# ---------------------------------------------------------------------------
def test_pauli_expansion_reconstructs_unitary():
    pauli = {
        'I': np.eye(2, dtype=complex),
        'X': cirq.unitary(cirq.X),
        'Y': cirq.unitary(cirq.Y),
        'Z': cirq.unitary(cirq.Z),
    }
    for x, z, a in [(0.25, 0.3, 0.15), (0.5, 0.0, 0.5), (1.0, 0.5, 0.25)]:
        g = _gate(x, z, a)
        expansion = g._pauli_expansion_()
        assert set(expansion.keys()) <= {'I', 'X', 'Y', 'Z'}
        assert len(expansion) >= 3
        reconstructed = sum(v * pauli[k] for k, v in expansion.items())
        np.testing.assert_allclose(reconstructed, cirq.unitary(g), atol=1e-9)


def test_pauli_expansion_parameterized_returns_not_implemented():
    g = _gate(sympy.Symbol('x'), 0.0, 0.0)
    assert g._pauli_expansion_() is NotImplemented


# ---------------------------------------------------------------------------
# Diagram, str, repr, json, qasm
# ---------------------------------------------------------------------------
def test_circuit_diagram_and_str():
    g = _gate(0.5, 0.25, -0.75)
    info = cirq.circuit_diagram_info(g)
    symbol = info.wire_symbols[0]
    assert symbol.startswith('PhXZ(')
    assert str(g) == symbol
    assert 'a=-0.75' in symbol
    assert 'x=0.5' in symbol
    assert 'z=0.25' in symbol


def test_repr_roundtrip():
    g = _gate(0.5, 0.25, -0.75)
    assert repr(g).startswith('cirq.PhasedXZGate(')
    cirq.testing.assert_equivalent_repr(g)


def test_json_roundtrip():
    g = _gate(0.5, 0.25, -0.75)
    d = g._json_dict_()
    assert set(d) == {'axis_phase_exponent', 'x_exponent', 'z_exponent'}
    text = cirq.to_json(g)
    assert cirq.read_json(json_text=text) == g


def test_qasm_emits_u_gate():
    g = _gate(0.5, 0.25, -0.75)
    args = cirq.QasmArgs(version='2.0', qubit_id_map={Q: 'q[0]'})
    result = cirq.qasm(g, args=args, qubits=(Q,))
    assert result.startswith('u3(')
    assert 'q[0]' in result
    # lmda=0.5-a=1.25, theta=x=0.5, phi=z+a-0.5=0.0
    assert 'pi*0.5' in result
    assert 'pi*1.25' in result


# ---------------------------------------------------------------------------
# Stabilizer effect / canonical Clifford
# ---------------------------------------------------------------------------
def test_has_stabilizer_effect():
    assert _gate(0.5, 0.0, 0.0)._has_stabilizer_effect_() is True
    assert _gate(0.0, 0.5, 0.0)._has_stabilizer_effect_() is True
    assert _gate(0.25, 0.0, 0.0)._has_stabilizer_effect_() is False
    assert _gate(sympy.Symbol('x'), 0.0, 0.0)._has_stabilizer_effect_() is False


def test_has_stabilizer_effect_tolerance():
    near = _gate(0.5 + 1e-9, 0.0, 0.0)
    assert near._has_stabilizer_effect_() is True


def test_canonical_clifford_exact_returns_self():
    g = _gate(0.5, 0.0, 0.0)
    assert g.canonical_clifford() is g


def test_canonical_clifford_snaps_near_values():
    near = _gate(0.5 + 1e-9, 0.0, 0.0)
    snapped = near.canonical_clifford()
    assert snapped is not None
    assert snapped is not near
    assert snapped == _gate(0.5, 0.0, 0.0)
    assert snapped.x_exponent == 0.5


def test_canonical_clifford_none_for_non_clifford_and_parameterized():
    assert _gate(0.25, 0.0, 0.0).canonical_clifford() is None
    assert _gate(sympy.Symbol('x'), 0.0, 0.0).canonical_clifford() is None


def test_all_canonical_clifford_params_roundtrip():
    for x, z, a in _clifford_as_phasedzx_params():
        g = _gate(x, z, a)
        assert g._has_stabilizer_effect_() is True
        assert g.canonical_clifford() == g


# ---------------------------------------------------------------------------
# Private module helpers
# ---------------------------------------------------------------------------
def test_canonical_xza_mod_2_basic():
    assert _canonical_xza_mod_2(0.5, 0.0, 0.0) == (0.5, 0.0, 0.0)
    assert _canonical_xza_mod_2(-0.5, 1.5, 2.0) == (0.5, 1.5, 1.0)


def test_canonical_xza_mod_2_matches_gate_canonical():
    for x, z, a in [(0.3, 0.7, -0.2), (-0.9, 1.4, 2.3), (1.0, 0.4, 0.1), (1.5, 3.3, 0.2)]:
        c = _gate(x, z, a)._canonical()
        helper = _canonical_xza_mod_2(x, z, a)
        canonical = (c.x_exponent, c.z_exponent, c.axis_phase_exponent)
        # The helper returns values in [0, 2); _canonical maps into (-1, +1].
        for h, e in zip(helper, canonical):
            assert (h - e) % 2 == pytest.approx(0.0, abs=1e-9)


def test_clifford_params_frozenset():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28
    assert (0.5, 0.0, 0.0) in params
    assert (0.0, 0.0, 0.0) in params
    assert (0.25, 0.0, 0.0) not in params
    assert _clifford_as_phasedzx_params() is params  # cached


# ---------------------------------------------------------------------------
# Refinement pass: extra edge cases and invariants
# ---------------------------------------------------------------------------
def test_zero_rotation_is_identity():
    g = _gate(0.0, 0.0, 0.0)
    np.testing.assert_allclose(cirq.unitary(g), np.eye(2), atol=1e-12)
    expansion = g._pauli_expansion_()
    assert expansion['I'] == pytest.approx(1.0)


def test_full_x_rotation_matches_x_gate_up_to_phase():
    g = _gate(1.0, 0.0, 0.0)
    cirq.testing.assert_allclose_up_to_global_phase(
        cirq.unitary(g), cirq.unitary(cirq.X), atol=1e-9
    )


@pytest.mark.parametrize('x', [-0.5, -2.5, 2.5, 4.5])
def test_unitary_half_integer_negative_and_large(x):
    g = _gate(x, 0.1, 0.2)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-9)


def test_properties_are_read_only():
    g = _gate(0.5, 0.25, 0.75)
    for name in ['x_exponent', 'z_exponent', 'axis_phase_exponent']:
        with pytest.raises(AttributeError):
            setattr(g, name, 0.1)


def test_decompose_parameterized_gate_keeps_symbol():
    x = sympy.Symbol('x')
    g = _gate(x, 0.0, 0.0)
    decomposed = list(g._decompose_([Q]))
    assert decomposed[1].gate.exponent == x
    assert cirq.is_parameterized(g)


def test_protocol_parameter_names_and_partial_resolution():
    x, y = sympy.symbols('x y')
    g = _gate(x + y, 0.0, 0.0)
    assert cirq.parameter_names(g) == {'x', 'y'}
    partial = cirq.resolve_parameters(g, {'x': 0.5})
    assert partial._is_parameterized_()
    assert partial._parameter_names_() == {'y'}


def test_from_matrix_of_clifford_is_stabilizer():
    for x, z, a in [(0.5, 0.0, 0.0), (0.5, 0.0, 0.5), (1.0, 0.0, 0.25)]:
        recovered = PhasedXZGate.from_matrix(cirq.unitary(_gate(x, z, a)))
        assert recovered._has_stabilizer_effect_() is True
        assert recovered.canonical_clifford() is not None


def test_pow_inverse_is_involution_for_inverse_pair():
    g = _gate(0.5, 0.25, 0.75)
    inv = g**-1
    assert (inv**-1) == g
    cirq.testing.assert_allclose_up_to_global_phase(
        cirq.unitary(inv), cirq.unitary(g).conj().T, atol=1e-9
    )

