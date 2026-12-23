# === Segment 0 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_init_and_properties_s0_1():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g.x_exponent == 0.3
    assert g.z_exponent == 0.4
    assert g.axis_phase_exponent == 0.5
    assert g.num_qubits() == 1

def test_unitary_matches_decomposition_s0_2():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g._decompose_([q]))
    u_circuit = circuit.unitary(qubit_order=[q])
    u_gate = cirq.unitary(g)
    np.testing.assert_allclose(u_circuit, u_gate, atol=1e-08)

def test_unitary_is_unitary_s0_3():
    rng = np.random.default_rng(42)
    for _ in range(10):
        g = PhasedXZGate(x_exponent=float(rng.uniform(-2, 2)), z_exponent=float(rng.uniform(-2, 2)), axis_phase_exponent=float(rng.uniform(-2, 2)))
        u = cirq.unitary(g)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-08)

def test_unitary_half_integer_x_s0_4():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]])
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_from_zyz_exponents_s0_5():
    g = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.2, z1=0.3)
    assert g.x_exponent == 0.2
    assert g.z_exponent == 0.1 + 0.3
    assert g.axis_phase_exponent == -0.1 + 0.5

def test_from_matrix_roundtrip_s0_6():
    rng = np.random.default_rng(42)
    for _ in range(5):
        g = PhasedXZGate(x_exponent=float(rng.uniform(-1, 1)), z_exponent=float(rng.uniform(-1, 1)), axis_phase_exponent=float(rng.uniform(-1, 1)))
        u = cirq.unitary(g)
        g2 = PhasedXZGate.from_matrix(u)
        u2 = cirq.unitary(g2)
        phase = u2[0, 0] / u[0, 0]
        np.testing.assert_allclose(u2, phase * u, atol=1e-08)

def test_with_z_exponent_s0_7():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    g2 = g.with_z_exponent(0.9)
    assert g2.x_exponent == 0.3
    assert g2.z_exponent == 0.9
    assert g2.axis_phase_exponent == 0.5

def test_canonical_s0_8():
    g = PhasedXZGate(x_exponent=-0.5, z_exponent=2.5, axis_phase_exponent=3.0)
    c = g._canonical()
    assert 0 <= c.x_exponent <= 1
    assert -1 <= c.z_exponent <= 1
    assert -1 <= c.axis_phase_exponent <= 1
    u = cirq.unitary(g)
    uc = cirq.unitary(c)
    phase = uc[0, 0] / u[0, 0]
    np.testing.assert_allclose(uc, phase * u, atol=1e-08)

def test_canonical_x_zero_s0_9():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.7)
    c = g._canonical()
    assert c.axis_phase_exponent == 0

def test_canonical_x_one_s0_10():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.z_exponent == 0.0

def test_resolve_parameters_s0_11():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.4, axis_phase_exponent=0.5)
    resolved = cirq.resolve_parameters(g, {'x': 0.3})
    assert resolved.x_exponent == 0.3
    assert resolved.z_exponent == 0.4
    assert resolved.axis_phase_exponent == 0.5

def test_resolve_parameters_complex_raises_s0_12():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.4, axis_phase_exponent=0.5)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'x': 1 + 2j})

def test_phase_by_s0_13():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    g2 = g._phase_by_(0.25, 0)
    assert g2.axis_phase_exponent == 0.5 + 0.5
    assert g2.x_exponent == 0.3
    assert g2.z_exponent == 0.4

def test_pauli_expansion_s0_14():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    expansion = g._pauli_expansion_()
    u = cirq.unitary(g)
    pauli = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.array([[1, 0], [0, -1]])}
    u_reconstructed = sum((expansion[k] * pauli[k] for k in expansion))
    np.testing.assert_allclose(u_reconstructed, u, atol=1e-08)

def test_pauli_expansion_parameterized_s0_15():
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g._pauli_expansion_() is NotImplemented

def test_circuit_diagram_info_s0_16():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    info = cirq.circuit_diagram_info(g)
    assert 'PhXZ' in info.wire_symbols[0]
    assert 'a=0.5' in info.wire_symbols[0]
    assert 'x=0.3' in info.wire_symbols[0]
    assert 'z=0.4' in info.wire_symbols[0]

def test_str_and_repr_s0_17():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    s = str(g)
    assert 'PhXZ' in s
    r = repr(g)
    assert 'cirq.PhasedXZGate' in r
    g2 = eval(r)
    assert g2 == g

def test_json_dict_s0_18():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.3
    assert d['z_exponent'] == 0.4
    assert d['axis_phase_exponent'] == 0.5

def test_has_stabilizer_effect_s0_19():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert not g._has_stabilizer_effect_()
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not g._has_stabilizer_effect_()

def test_canonical_clifford_s0_20():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c == g
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g.canonical_clifford() is None
    g = PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c.x_exponent == 0.5

def test_canonical_xza_mod_2_s0_21():
    assert _canonical_xza_mod_2(0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)
    assert _canonical_xza_mod_2(-0.5, 0.0, 0.0) == (0.5, 0.0, 1.0)
    assert _canonical_xza_mod_2(1.5, 0.0, 0.0) == (0.5, 0.0, 1.0)
    assert _canonical_xza_mod_2(1.0, 0.5, 0.0) == (1.0, 0.0, 0.25)

def test_clifford_as_phasedzx_params_s0_22():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params
    assert (0.3, 0.4, 0.5) not in params

def test_decompose_s0_23():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    q = cirq.LineQubit(0)
    ops = list(g._decompose_([q]))
    assert len(ops) == 3
    assert isinstance(ops[0].gate, cirq.ZPowGate)
    assert isinstance(ops[1].gate, cirq.XPowGate)
    assert isinstance(ops[2].gate, cirq.ZPowGate)

# === Segment 1 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_pow_identity_and_inverse_s1_1():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g ** 1 is g
    inv = g ** (-1)
    assert isinstance(inv, PhasedXZGate)
    assert inv.x_exponent == -0.3
    assert inv.z_exponent == -0.4
    assert inv.axis_phase_exponent == 0.4 + 0.5
    q = cirq.LineQubit(0)
    u = cirq.unitary(cirq.Circuit(g(q), inv(q)))
    np.testing.assert_allclose(u, np.eye(2), atol=1e-08)

def test_pow_unsupported_returns_notimplemented_s1_2():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g.__pow__(2) is NotImplemented
    assert g.__pow__(0.5) is NotImplemented
    assert g.__pow__(-2) is NotImplemented

def test_pow_inverse_unitary_matches_inverse_s1_3():
    g = PhasedXZGate(x_exponent=0.25, z_exponent=-0.6, axis_phase_exponent=0.1)
    inv = g ** (-1)
    ug = cirq.unitary(g)
    uinv = cirq.unitary(inv)
    np.testing.assert_allclose(uinv @ ug, np.eye(2), atol=1e-08)

def test_resolve_parameters_real_complex_values_s1_4():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': 0.25, 'z': 0.5, 'a': 0.75})
    resolved = cirq.resolve_parameters(g, resolver)
    assert isinstance(resolved, PhasedXZGate)
    assert resolved.x_exponent == 0.25
    assert resolved.z_exponent == 0.5
    assert resolved.axis_phase_exponent == 0.75
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)

def test_resolve_parameters_integer_becomes_float_s1_5():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': 1, 'z': 2, 'a': 3})
    resolved = cirq.resolve_parameters(g, resolver)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.x_exponent == 1.0
    assert resolved.z_exponent == 2.0
    assert resolved.axis_phase_exponent == 3.0

def test_resolve_parameters_complex_raises_z_s1_6():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': 0.1, 'z': 1 + 2j, 'a': 0.3})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, resolver)

def test_resolve_parameters_complex_raises_x_s1_7():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': 1 + 1j, 'z': 0.2, 'a': 0.3})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, resolver)

def test_resolve_parameters_complex_raises_axis_phase_s1_8():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': 0.1, 'z': 0.2, 'a': 2 - 3j})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, resolver)

def test_resolve_parameters_recursive_s1_9():
    x = sympy.Symbol('x')
    y = sympy.Symbol('y')
    g = PhasedXZGate(x_exponent=x, z_exponent=y, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({'x': y, 'y': 0.4})
    resolved = cirq.resolve_parameters(g, resolver, recursive=True)
    assert resolved.x_exponent == 0.4
    assert resolved.z_exponent == 0.4
    assert resolved.axis_phase_exponent == 0.0

# === Segment 2 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_from_zyz_angles_identity_s2_1():
    gate = PhasedXZGate.from_zyz_angles(0.0, 0.0, 0.0)
    np.testing.assert_allclose(cirq.unitary(gate), np.eye(2), atol=1e-08)

def test_canonical_x_zero_axis_phase_irrelevant_s2_2():
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.4, axis_phase_exponent=0.7)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(canonical), atol=1e-08)

def test_canonical_z_gt_one_s2_3():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=1.5, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.z_exponent == pytest.approx(-0.5)
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(canonical), atol=1e-08)

def test_canonical_axis_phase_gt_one_s2_4():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=1.5)
    canonical = gate._canonical()
    assert canonical.axis_phase_exponent == pytest.approx(-0.5)
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(canonical), atol=1e-08)

def test_canonical_symbolic_passthrough_s2_5():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical = gate._canonical()
    assert canonical.x_exponent == x
    assert canonical.z_exponent == z
    assert canonical.axis_phase_exponent == a

# === Segment 3 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_canonical_x_greater_than_one_s3_1():
    gate = PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.5)
    assert c.z_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(1.0)

def test_canonical_x_greater_than_one_with_axis_phase_s3_2():
    gate = PhasedXZGate(x_exponent=1.7, z_exponent=0.0, axis_phase_exponent=0.2)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.z_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(-0.8)

def test_canonical_x_negative_and_greater_than_one_s3_3():
    gate = PhasedXZGate(x_exponent=-1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.5)
    assert c.z_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_x_exactly_one_with_z_s3_4():
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(1.0)
    assert c.z_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.25)

def test_canonical_x_exactly_one_with_negative_z_s3_5():
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=-0.5, axis_phase_exponent=0.0)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(1.0)
    assert c.z_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(-0.25)

def test_canonical_x_zero_axis_phase_irrelevant_s3_6():
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.z_exponent == pytest.approx(0.3)
    assert c.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_z_wraps_above_one_s3_7():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=1.5, axis_phase_exponent=0.0)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.z_exponent == pytest.approx(-0.5)
    assert c.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_axis_phase_wraps_above_one_s3_8():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=1.5)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.z_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(-0.5)

def test_value_equality_values_parameterized_s3_9():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    vals = gate._value_equality_values_()
    assert vals == (x, z, a)

def test_value_equality_values_parameterized_partial_s3_10():
    x = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x, z_exponent=0.4, axis_phase_exponent=0.5)
    vals = gate._value_equality_values_()
    assert vals == (x, 0.4, 0.5)

def test_value_equality_values_non_parameterized_s3_11():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert isinstance(v, cirq.PeriodicValue)
        assert v.period == 2
    c = gate._canonical()
    assert vals[0].value == pytest.approx(c.x_exponent)
    assert vals[1].value == pytest.approx(c.z_exponent)
    assert vals[2].value == pytest.approx(c.axis_phase_exponent)

def test_value_equality_parameterized_gates_equal_s3_12():
    x = sympy.Symbol('x')
    g1 = PhasedXZGate(x_exponent=x, z_exponent=0.4, axis_phase_exponent=0.5)
    g2 = PhasedXZGate(x_exponent=x, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g1 == g2
    assert hash(g1) == hash(g2)

def test_value_equality_parameterized_gates_not_equal_s3_13():
    x = sympy.Symbol('x')
    y = sympy.Symbol('y')
    g1 = PhasedXZGate(x_exponent=x, z_exponent=0.4, axis_phase_exponent=0.5)
    g2 = PhasedXZGate(x_exponent=y, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g1 != g2

def test_value_equality_non_parameterized_not_equal_s3_14():
    g1 = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    g2 = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.6)
    assert g1 != g2

# === Segment 4 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _ref_unitary(a, x, z):
    """First-principles reference: Z^{-a} X^x Z^{a+z} in time order."""
    z1 = np.diag([1.0, np.exp(1j * np.pi * -a)])
    xm = np.array([[np.cos(np.pi * x / 2), -1j * np.sin(np.pi * x / 2)], [-1j * np.sin(np.pi * x / 2), np.cos(np.pi * x / 2)]])
    z2 = np.diag([1.0, np.exp(1j * np.pi * (a + z))])
    return z2 @ xm @ z1

def test_qsc_noobs_r1_pow_inverse_roundtrip_s4_1():
    for a, x, z in [(0.37, 0.73, 0.41), (0.9, 0.5, 1.3), (-0.23, 1.37, 0.61)]:
        g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        g_inv = g ** (-1)
        u = cirq.unitary(g)
        u_inv = cirq.unitary(g_inv)
        np.testing.assert_allclose(u @ u_inv, np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-06, atol=1e-07)
        assert g ** 1 is g
        assert g.__pow__(0.5) is NotImplemented

def test_qsc_noobs_r1_from_matrix_roundtrip_s4_2():
    rng = np.random.default_rng(42)
    for _ in range(5):
        Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Q, R = np.linalg.qr(Z)
        ph = np.diag(R) / np.abs(np.diag(R))
        U = Q * ph
        g = PhasedXZGate.from_matrix(U)
        u_g = cirq.unitary(g)
        overlap = abs(np.trace(U.conj().T @ u_g)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
        assert 0 <= g.x_exponent <= 1

def test_qsc_noobs_r1_from_zyz_angles_and_exponents_s4_3():
    z0, y, z1 = (0.37, 0.73, 0.41)
    g_rad = PhasedXZGate.from_zyz_angles(z0, y, z1)
    g_exp = PhasedXZGate.from_zyz_exponents(z0 / np.pi, y / np.pi, z1 / np.pi)
    np.testing.assert_allclose(cirq.unitary(g_rad), cirq.unitary(g_exp), rtol=1e-06, atol=1e-07)
    z0m = np.diag([1.0, np.exp(1j * z0)])
    ym = np.array([[np.cos(y / 2), -np.sin(y / 2)], [np.sin(y / 2), np.cos(y / 2)]])
    z1m = np.diag([1.0, np.exp(1j * z1)])
    ref = z1m @ ym @ z0m
    overlap = abs(np.trace(ref.conj().T @ cirq.unitary(g_rad))) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_expansion_matches_unitary_s4_4():
    for a, x, z in [(0.37, 0.73, 0.41), (0.9, 0.5, 1.3), (-0.23, 1.37, 0.61)]:
        g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        pe = g._pauli_expansion_()
        u = cirq.unitary(g)
        I = np.eye(2)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        recon = pe['I'] * I + pe['X'] * X + pe['Y'] * Y + pe['Z'] * Z
        np.testing.assert_allclose(recon, u, rtol=1e-06, atol=1e-07)
        assert abs(pe['X'].imag) > 0.001 or abs(pe['Y'].imag) > 0.001

def test_qsc_noobs_r1_pauli_expansion_parameterized_returns_notimplemented_s4_5():
    g = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=sympy.Symbol('x'), z_exponent=0.3)
    assert g._pauli_expansion_() is NotImplemented

def test_qsc_noobs_r1_resolve_parameters_complex_raises_s4_6():
    x = sympy.Symbol('x')
    g = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x, z_exponent=0.3)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, cirq.ParamResolver({'x': 0.5 + 0.5j}))
    g2 = PhasedXZGate(axis_phase_exponent=x, x_exponent=0.5, z_exponent=0.3)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g2, cirq.ParamResolver({'x': 1j}))
    g3 = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.5, z_exponent=x)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g3, cirq.ParamResolver({'x': 0.3 - 0.2j}))

def test_qsc_noobs_r1_resolve_parameters_int_to_float_s4_7():
    x = sympy.Symbol('x')
    g = PhasedXZGate(axis_phase_exponent=x, x_exponent=x, z_exponent=x)
    resolved = cirq.resolve_parameters(g, cirq.ParamResolver({'x': 1}))
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.x_exponent == 1.0

def test_qsc_noobs_r1_value_equality_parameterized_s4_8():
    x = sympy.Symbol('x')
    g1 = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x, z_exponent=0.3)
    g2 = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x, z_exponent=0.3)
    g3 = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x, z_exponent=0.4)
    assert g1 == g2
    assert g1 != g3

def test_qsc_noobs_r1_num_qubits_and_has_unitary_s4_9():
    g = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    assert g._num_qubits_() == 1
    assert g.num_qubits() == 1
    assert g._has_unitary_()
    assert cirq.has_unitary(g)

def test_qsc_noobs_r1_diagram_and_str_repr_s4_10():
    g = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    s = str(g)
    assert s.startswith('PhXZ(')
    assert 'a=0.37' in s
    assert 'x=0.73' in s
    assert 'z=0.41' in s
    r = repr(g)
    assert r.startswith('cirq.PhasedXZGate(')
    assert 'axis_phase_exponent=0.37' in r
    assert 'x_exponent=0.73' in r
    assert 'z_exponent=0.41' in r
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols[0] == s

def test_qsc_noobs_r1_json_roundtrip_s4_11():
    g = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    d = g._json_dict_()
    assert d['axis_phase_exponent'] == 0.37
    assert d['x_exponent'] == 0.73
    assert d['z_exponent'] == 0.41
    g2 = PhasedXZGate(**d)
    assert g == g2
    np.testing.assert_allclose(cirq.unitary(g2), cirq.unitary(g), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_stabilizer_effect_and_canonical_clifford_s4_12():
    g_nc = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    assert not g_nc._has_stabilizer_effect_()
    assert g_nc.canonical_clifford() is None
    g_c = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.5, z_exponent=0.0)
    assert g_c._has_stabilizer_effect_()
    cc = g_c.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(cirq.unitary(cc), cirq.unitary(g_c), rtol=1e-06, atol=1e-07)
    g_noisy = PhasedXZGate(axis_phase_exponent=1e-09, x_exponent=0.5 + 1e-09, z_exponent=-1e-09)
    assert g_noisy._has_stabilizer_effect_()
    cc2 = g_noisy.canonical_clifford()
    assert cc2 is not None
    assert cc2.x_exponent == 0.5
    assert cc2.z_exponent == 0.0
    assert cc2.axis_phase_exponent == 0.0
    g_p = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=sympy.Symbol('x'), z_exponent=0.0)
    assert not g_p._has_stabilizer_effect_()
    assert g_p.canonical_clifford() is None

def test_qsc_noobs_r1_clifford_table_all_entries_are_stabilizer_s4_13():
    table = _clifford_as_phasedzx_params()
    assert len(table) == 28
    for x, z, a in table:
        g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        assert g._has_stabilizer_effect_(), f'{(x, z, a)} should be Clifford'
        cc = g.canonical_clifford()
        assert cc is not None
        np.testing.assert_allclose(cirq.unitary(cc), cirq.unitary(g), rtol=1e-06, atol=1e-07)
        u = cirq.unitary(g)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_canonical_xza_mod_2_edge_cases_s4_14():
    assert _canonical_xza_mod_2(0.0, 0.5, 0.7) == (0.0, 0.5, 0.0)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.3, 0.2)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.2)
    x, z, a = _canonical_xza_mod_2(1.5, 0.3, 0.2)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.2)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.2)
    assert x == pytest.approx(1.0)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(0.45)
    x, z, a = _canonical_xza_mod_2(0.5, 2.3, 2.7)
    assert z == pytest.approx(0.3)
    assert a == pytest.approx(0.7)

def test_qsc_noobs_r1_circuit_heisenberg_pauli_transfer_s4_15():
    a, x, z = (0.37, 0.73, 0.41)
    g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    U = cirq.unitary(g)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    T = np.zeros((4, 4), dtype=complex)
    names = ['I', 'X', 'Y', 'Z']
    for i, P in enumerate(names):
        for j, Q in enumerate(names):
            T[i, j] = np.trace(U.conj().T @ paulis[P] @ U @ paulis[Q]) / 2
    np.testing.assert_allclose(T @ T.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(T[0], [1, 0, 0, 0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_on_complex_statevector_s4_16():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    a, x, z = (0.37, 0.73, 0.41)
    g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    result = circuit.final_state_vector(initial_state=psi)
    expected = cirq.unitary(g) @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-06, atol=1e-07)
    assert abs(result[1].imag) > 0.001

def test_qsc_noobs_r1_adjoint_equivariance_s4_17():
    a, x, z = (0.37, 0.73, 0.41)
    g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    U = cirq.unitary(g)
    g_inv = g ** (-1)
    U_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-06, atol=1e-07)
    g_conj = PhasedXZGate(axis_phase_exponent=-a, x_exponent=-x, z_exponent=-z)
    U_conj = cirq.unitary(g_conj)
    np.testing.assert_allclose(U_conj, U.conj(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_parameterized_equality_values_s4_18():
    x = sympy.Symbol('x')
    g = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x, z_exponent=0.3)
    vals = g._value_equality_values_()
    assert vals == (x, 0.3, 0.5)
    g2 = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.73, z_exponent=0.3)
    vals2 = g2._value_equality_values_()
    assert len(vals2) == 3
    assert all((isinstance(v, cirq.PeriodicValue) for v in vals2))
    assert vals2[0].period == 2
    assert vals2[1].period == 2
    assert vals2[2].period == 2

def test_qsc_noobs_r1_value_equality_values_cls_s4_19():
    g = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    cls = g._value_equality_values_cls_()
    assert cls is PhasedXZGate

def test_qsc_noobs_r1_phase_by_asserts_qubit_index_s4_20():
    g = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    with pytest.raises(AssertionError):
        g._phase_by_(0.25, 1)

def test_qsc_noobs_r1_unitary_parameterized_returns_none_s4_21():
    x = sympy.Symbol('x')
    g = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x, z_exponent=0.3)
    assert g._unitary_() is None
    assert cirq.unitary(g, default=None) is None

def test_qsc_noobs_r1_canonical_parameterized_passthrough_s4_22():
    x = sympy.Symbol('x')
    g = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x, z_exponent=0.3)
    c = g._canonical()
    assert c.x_exponent == x
    assert c.axis_phase_exponent == 0.5
    assert c.z_exponent == pytest.approx(0.3)

def test_qsc_noobs_r1_canonical_x_zero_resets_axis_s4_23():
    g = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.0, z_exponent=0.41)
    c = g._canonical()
    assert c.x_exponent == 0.0
    assert c.axis_phase_exponent == 0.0
    assert c.z_exponent == pytest.approx(0.41)
    np.testing.assert_allclose(cirq.unitary(c), cirq.unitary(g), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_canonical_z_and_a_mod_2_s4_24():
    g = PhasedXZGate(axis_phase_exponent=2.7, x_exponent=0.5, z_exponent=2.3)
    c = g._canonical()
    assert c.z_exponent == pytest.approx(0.3)
    assert c.axis_phase_exponent == pytest.approx(0.7)
    np.testing.assert_allclose(cirq.unitary(c), cirq.unitary(g), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_canonical_z_negative_wrap_s4_25():
    g = PhasedXZGate(axis_phase_exponent=0.2, x_exponent=0.5, z_exponent=-1.7)
    c = g._canonical()
    assert c.z_exponent == pytest.approx(0.3)
    np.testing.assert_allclose(cirq.unitary(c), cirq.unitary(g), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_canonical_a_negative_wrap_s4_26():
    g = PhasedXZGate(axis_phase_exponent=-1.7, x_exponent=0.5, z_exponent=0.2)
    c = g._canonical()
    assert c.axis_phase_exponent == pytest.approx(0.3)
    np.testing.assert_allclose(cirq.unitary(c), cirq.unitary(g), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_canonical_x_exactly_two_s4_27():
    g = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=2.0, z_exponent=0.41)
    c = g._canonical()
    assert c.x_exponent == 0.0
    assert c.axis_phase_exponent == 0.0
    np.testing.assert_allclose(cirq.unitary(c), cirq.unitary(g), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_canonical_x_exactly_one_z_zero_s4_28():
    g = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=1.0, z_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == 1.0
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == pytest.approx(0.37)
    np.testing.assert_allclose(cirq.unitary(c), cirq.unitary(g), rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _ref_phased_xz_unitary(a, x, z):
    """Independent first-principles reference for Z^{-a} X^x Z^{a+z} (time order)."""

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)
    c = np.cos(np.pi * x / 2)
    s = np.sin(np.pi * x / 2)
    xpow = np.array([[c, 1j * s], [1j * s, c]], dtype=complex)
    return zpow(a + z) @ xpow @ zpow(-a)

def test_qsc_noobs_r2_parameter_names_union_of_all_three_exponents_s5_1():
    """Exercise _parameter_names_ (line 237) with symbols in each exponent slot."""
    a_sym = sympy.Symbol('alpha')
    x_sym = sympy.Symbol('xi')
    z_sym = sympy.Symbol('zeta')
    g_all = PhasedXZGate(axis_phase_exponent=a_sym, x_exponent=x_sym, z_exponent=z_sym)
    assert cirq.parameter_names(g_all) == {'alpha', 'xi', 'zeta'}
    assert cirq.is_parameterized(g_all)
    g_x = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=x_sym, z_exponent=0.2)
    assert cirq.parameter_names(g_x) == {'xi'}
    g_z = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=z_sym)
    assert cirq.parameter_names(g_z) == {'zeta'}
    g_a = PhasedXZGate(axis_phase_exponent=a_sym, x_exponent=0.2, z_exponent=0.3)
    assert cirq.parameter_names(g_a) == {'alpha'}
    g_none = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    assert cirq.parameter_names(g_none) == set()
    g_expr = PhasedXZGate(axis_phase_exponent=a_sym + 0.5, x_exponent=x_sym * 2, z_exponent=z_sym - a_sym)
    assert cirq.parameter_names(g_expr) == {'alpha', 'xi', 'zeta'}

def test_qsc_noobs_r2_decompose_matches_unitary_s5_2():
    """_decompose_ circuit must reproduce the gate unitary up to global phase."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate._decompose_([q]))
    u_circuit = cirq.unitary(circuit)
    u_gate = cirq.unitary(gate)
    overlap = abs(np.trace(u_gate.conj().T @ u_circuit)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pow_inverse_roundtrip_s5_3():
    """g ** -1 must be the exact inverse of g (up to global phase)."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    inv = gate ** (-1)
    u = cirq.unitary(gate)
    u_inv = cirq.unitary(inv)
    np.testing.assert_allclose(u_inv @ u, np.eye(2), rtol=1e-06, atol=1e-07)
    assert gate ** 1 is gate

def test_qsc_noobs_r2_from_matrix_roundtrip_s5_4():
    """from_matrix(gate.unitary) must recover an equivalent gate."""
    rng = np.random.default_rng(7)
    for _ in range(5):
        a, x, z = rng.uniform(-1.5, 1.5, size=3)
        gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        u = cirq.unitary(gate)
        recovered = PhasedXZGate.from_matrix(u)
        u_rec = cirq.unitary(recovered)
        overlap = abs(np.trace(u.conj().T @ u_rec)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_canonical_idempotent_and_equality_s5_5():
    """_canonical must be idempotent and preserve the unitary."""
    rng = np.random.default_rng(11)
    for _ in range(6):
        a, x, z = rng.uniform(-3.0, 3.0, size=3)
        gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        c1 = gate._canonical()
        c2 = c1._canonical()
        assert c1 == c2
        u = cirq.unitary(gate)
        u_c = cirq.unitary(c1)
        overlap = abs(np.trace(u.conj().T @ u_c)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_canonical_xza_mod_2_boundaries_s5_6():
    """Boundary behavior of _canonical_xza_mod_2 for x=0, x>1, x==1 with z!=0."""
    assert _canonical_xza_mod_2(0.0, 0.3, 0.7) == (0.0, 0.3, 0.0)
    x, z, a = _canonical_xza_mod_2(1.5, 0.2, 0.1)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.1)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.25)
    assert x == pytest.approx(1.0)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(0.5)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_qsc_noobs_r2_clifford_detection_and_canonical_clifford_s5_7():
    """Clifford parameter table membership and canonical_clifford behavior."""
    g_x = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=1.0, z_exponent=0.0)
    assert g_x._has_stabilizer_effect_()
    assert g_x.canonical_clifford() == g_x
    g_s = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.5)
    assert g_s._has_stabilizer_effect_()
    g_nc = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    assert not g_nc._has_stabilizer_effect_()
    assert g_nc.canonical_clifford() is None
    g_param = PhasedXZGate(axis_phase_exponent=sympy.Symbol('a'), x_exponent=0.5, z_exponent=0.0)
    assert not g_param._has_stabilizer_effect_()
    assert g_param.canonical_clifford() is None
    for x, z, a in _clifford_as_phasedzx_params():
        g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        assert g._has_stabilizer_effect_(), (x, z, a)

def test_qsc_noobs_r2_pauli_expansion_matches_unitary_s5_8():
    """_pauli_expansion_ coefficients must reconstruct the unitary exactly."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    expansion = gate._pauli_expansion_()
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    u = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phase_by_shifts_axis_phase_s5_9():
    """_phase_by_ must shift axis_phase_exponent by 2*phase_turns."""
    gate = PhasedXZGate(axis_phase_exponent=0.2, x_exponent=0.5, z_exponent=0.3)
    phased = gate._phase_by_(0.25, 0)
    assert phased.axis_phase_exponent == pytest.approx(0.2 + 0.5)
    assert phased.x_exponent == pytest.approx(0.5)
    assert phased.z_exponent == pytest.approx(0.3)

def test_qsc_noobs_r2_from_zyz_angles_matches_reference_s5_10():
    """from_zyz_angles must produce a gate matching the ZYZ rotation."""
    z0, y, z1 = (0.37, 0.73, 0.41)
    gate = PhasedXZGate.from_zyz_angles(z0, y, z1)
    u = cirq.unitary(gate)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * t)]).astype(complex)

    def ypow(t):
        c, s = (np.cos(t / 2), np.sin(t / 2))
        return np.array([[c, -s], [s, c]], dtype=complex)
    u_ref = zpow(z1) @ ypow(y) @ zpow(z0)
    overlap = abs(np.trace(u_ref.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_resolve_parameters_rejects_complex_s5_11():
    """Resolving to a complex exponent must raise ValueError."""
    gate = PhasedXZGate(axis_phase_exponent=sympy.Symbol('a'), x_exponent=0.5, z_exponent=0.25)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, cirq.ParamResolver({'a': 0.5 + 0.5j}))

def test_qsc_noobs_r2_json_roundtrip_s5_12():
    """JSON serialization round-trip preserves the gate."""
    gate = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    data = cirq.to_json(gate)
    restored = cirq.read_json(json_text=data)
    assert restored == gate
    np.testing.assert_allclose(cirq.unitary(restored), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
