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

def test_qsc_r1_pauli_expansion_all_keys_exact_complex_values_s4_1():
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    expansion = gate._pauli_expansion_()
    coeffs = {k: expansion[k] for k in ('I', 'X', 'Y', 'Z')}
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U_ref = coeffs['I'] * I + coeffs['X'] * X + coeffs['Y'] * Y + coeffs['Z'] * Z
    np.testing.assert_allclose(U_ref, cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx, sx = (np.cos(x_angle), np.sin(x_angle))
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for k in ('I', 'X', 'Y', 'Z'):
        assert np.iscomplexobj(coeffs[k])
        np.testing.assert_allclose(coeffs[k], expected[k], rtol=1e-06, atol=1e-07)
    for k in ('I', 'X', 'Y', 'Z'):
        assert abs(coeffs[k]) > 0.001
        assert abs(np.imag(coeffs[k])) > 0.001

def test_qsc_r1_pauli_expansion_parameterized_returns_notimplemented_s4_2():
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=sympy.Symbol('x'), z_exponent=0.25)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r1_pauli_expansion_identity_and_z_only_s4_3():
    gate = PhasedXZGate(axis_phase_exponent=0.3, x_exponent=0.0, z_exponent=0.6)
    exp = gate._pauli_expansion_()
    assert abs(exp['X']) < 1e-12
    assert abs(exp['Y']) < 1e-12
    np.testing.assert_allclose(exp['I'], np.exp(1j * np.pi * 0.6 / 2) * np.cos(np.pi * 0.6 / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(exp['Z'], -1j * np.exp(1j * np.pi * 0.6 / 2) * np.sin(np.pi * 0.6 / 2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_unitary_matches_decomposition_and_is_unitary_s4_4():
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    U = cirq.unitary(gate)
    assert U.shape == (2, 2)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    q = cirq.LineQubit(0)
    ops_list = list(cirq.decompose_once(gate.on(q)))
    U_dec = np.eye(2, dtype=complex)
    for op in ops_list:
        U_dec = cirq.unitary(op) @ U_dec
    np.testing.assert_allclose(U_dec, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_canonical_preserves_unitary_and_equality_s4_5():
    cases = [(-0.37, 0.41, 0.73), (1.73, 0.41, 0.37), (1.0, 0.6, 0.2), (0.3, 2.9, 3.7), (0.0, 0.5, 0.9)]
    for a, x, z in cases:
        gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        canon = gate._canonical()
        U = cirq.unitary(gate)
        Uc = cirq.unitary(canon)
        overlap = abs(np.trace(Uc.conj().T @ U)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
        assert 0.0 <= canon.x_exponent <= 1.0
        assert -1.0 <= canon.z_exponent <= 1.0
        assert -1.0 <= canon.axis_phase_exponent <= 1.0
        assert gate == canon

def test_qsc_r1_canonical_xza_mod_2_helper_s4_6():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.3, 0.2)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.2)
    assert z == pytest.approx(0.3)
    x, z, a = _canonical_xza_mod_2(0.0, 0.3, 0.7)
    assert x == 0.0
    assert a == 0.0
    x, z, a = _canonical_xza_mod_2(1.5, 0.3, 0.2)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.2)
    x, z, a = _canonical_xza_mod_2(1.0, 0.6, 0.2)
    assert x == pytest.approx(1.0)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(0.5)

def test_qsc_r1_from_matrix_roundtrip_generic_unitary_s4_7():
    rng = np.random.default_rng(42)
    for _ in range(5):
        Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Q, R = np.linalg.qr(Z)
        ph = np.diag(R) / np.abs(np.diag(R))
        U = Q * ph
        gate = PhasedXZGate.from_matrix(U)
        U_rec = cirq.unitary(gate)
        overlap = abs(np.trace(U_rec.conj().T @ U)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_from_zyz_angles_and_exponents_s4_8():
    z0, y, z1 = (0.37, 0.73, 0.41)
    g_rad = PhasedXZGate.from_zyz_angles(z0, y, z1)
    g_exp = PhasedXZGate.from_zyz_exponents(z0 / np.pi, y / np.pi, z1 / np.pi)
    np.testing.assert_allclose(cirq.unitary(g_rad), cirq.unitary(g_exp), rtol=1e-06, atol=1e-07)
    q = cirq.LineQubit(0)
    U_ref = cirq.unitary(cirq.Z(q) ** (z1 / np.pi)) @ cirq.unitary(cirq.Y(q) ** (y / np.pi)) @ cirq.unitary(cirq.Z(q) ** (z0 / np.pi))
    overlap = abs(np.trace(cirq.unitary(g_rad).conj().T @ U_ref)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_parameterized_gate_behavior_s4_9():
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x_sym, z_exponent=0.25)
    assert gate._is_parameterized_()
    assert gate._has_unitary_() is False
    assert gate._unitary_() is None
    assert gate._parameter_names_() == {'x'}
    vals = gate._value_equality_values_()
    assert vals == (x_sym, 0.25, 0.5)
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'x': 0.73}), recursive=False)
    assert not resolved._is_parameterized_()
    assert resolved.x_exponent == pytest.approx(0.73)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.73, z_exponent=0.25)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_resolve_parameters_rejects_complex_s4_10():
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x_sym, z_exponent=0.25)
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(cirq.ParamResolver({'x': 0.5 + 0.5j}), recursive=False)

def test_qsc_r1_phase_by_and_with_z_exponent_s4_11():
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    phased = gate._phase_by_(0.125, 0)
    assert phased.axis_phase_exponent == pytest.approx(a + 0.25)
    assert phased.x_exponent == pytest.approx(x)
    assert phased.z_exponent == pytest.approx(z)
    wz = gate.with_z_exponent(0.9)
    assert wz.z_exponent == pytest.approx(0.9)
    assert wz.x_exponent == pytest.approx(x)
    assert wz.axis_phase_exponent == pytest.approx(a)
    assert not np.allclose(cirq.unitary(wz), cirq.unitary(gate))

def test_qsc_r1_clifford_detection_and_canonical_clifford_s4_12():
    g_cliff = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.5, z_exponent=0.0)
    assert g_cliff._has_stabilizer_effect_()
    cc = g_cliff.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(cirq.unitary(cc), cirq.unitary(g_cliff), rtol=1e-06, atol=1e-07)
    g_non = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    assert not g_non._has_stabilizer_effect_()
    assert g_non.canonical_clifford() is None
    g_param = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=sympy.Symbol('x'), z_exponent=0.0)
    assert not g_param._has_stabilizer_effect_()
    assert g_param.canonical_clifford() is None

def test_qsc_r1_clifford_params_table_contains_expected_entries_s4_13():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.25) in params
    for x, z, a in list(params)[:8]:
        g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        assert g._has_stabilizer_effect_()

def test_qsc_r1_diagram_repr_json_s4_14():
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    s = str(gate)
    assert s.startswith('PhXZ(')
    assert 'a=' in s and 'x=' in s and ('z=' in s)
    r = repr(gate)
    assert r.startswith('cirq.PhasedXZGate(')
    d = gate._json_dict_()
    assert d['axis_phase_exponent'] == pytest.approx(a)
    assert d['x_exponent'] == pytest.approx(x)
    assert d['z_exponent'] == pytest.approx(z)

def test_qsc_r1_num_qubits_and_equality_class_s4_15():
    gate = PhasedXZGate(axis_phase_exponent=0.3, x_exponent=0.4, z_exponent=0.5)
    assert gate._num_qubits_() == 1
    assert gate.num_qubits() == 1
    cls = gate._value_equality_values_cls_()
    assert cls is PhasedXZGate

# === Segment 5 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_inverse_power_roundtrip_s5_1():
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    inv = gate ** (-1)
    assert isinstance(inv, PhasedXZGate)
    U = cirq.unitary(gate)
    U_inv = cirq.unitary(inv)
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_inv @ U, np.eye(2), rtol=1e-06, atol=1e-07)
    assert gate ** 1 is gate
    with pytest.raises(TypeError):
        _ = gate ** 0.5

def test_qsc_r1_pauli_expansion_all_keys_s5_2():
    """Exercise every key of PhasedXZGate._pauli_expansion_ (I, X, Y, Z)."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    expansion = gate._pauli_expansion_()
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((2, 2), dtype=complex)
    for key, coeff in expansion.items():
        reconstructed += complex(coeff) * paulis[key]
    U = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, U, rtol=1e-06, atol=1e-07)
    for key, P in paulis.items():
        expected = np.trace(P.conj().T @ U) / 2.0
        np.testing.assert_allclose(complex(expansion[key]), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(complex(expansion['I']), np.trace(U) / 2.0, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_all_keys_exact_values_s6_1():
    """Exercise every key ('I','X','Y','Z') of _pauli_expansion_ and verify
    exact complex coefficients against the closed-form formula AND against
    the reconstructed 2x2 unitary."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    expansion = gate._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'missing key {key}'
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx, sx = (np.cos(x_angle), np.sin(x_angle))
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key, val in expected.items():
        assert np.isclose(expansion[key], val, rtol=1e-09, atol=1e-12), f'key {key}: got {expansion[key]}, expected {val}'
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(reconstructed, gate._unitary_(), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s6_2():
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=sympy.Symbol('x'), z_exponent=0.25)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r2_pauli_expansion_identity_and_pure_z_s6_3():
    ident = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.0)
    exp_i = ident._pauli_expansion_()
    assert np.isclose(exp_i['I'], 1.0, rtol=1e-12, atol=1e-12)
    for k in ('X', 'Y', 'Z'):
        assert np.isclose(exp_i[k], 0.0, atol=1e-12)
    zgate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.5)
    exp_z = zgate._pauli_expansion_()
    assert np.isclose(exp_z['X'], 0.0, atol=1e-12)
    assert np.isclose(exp_z['Y'], 0.0, atol=1e-12)
    assert abs(exp_z['Z']) > 1e-06
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    rec = sum((exp_z[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(rec, zgate._unitary_(), rtol=1e-09, atol=1e-12)

def test_qsc_r2_unitary_matches_decomposition_and_pauli_expansion_s6_4():
    """Differential: _unitary_ == product of decomposition gates == Pauli expansion."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    u = gate._unitary_()
    q = cirq.LineQubit(0)
    decomp_circuit = cirq.Circuit(gate._decompose_([q]))
    u_decomp = cirq.unitary(decomp_circuit)
    np.testing.assert_allclose(u, u_decomp, rtol=1e-09, atol=1e-12)
    exp = gate._pauli_expansion_()
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    u_pauli = sum((exp[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(u, u_pauli, rtol=1e-09, atol=1e-12)

def test_qsc_r2_unitary_half_integer_x_exponent_branch_s6_5():
    """Exercise the x % 1 == 0.5 branch of _unitary_."""
    for x in (0.5, 1.5, -0.5):
        gate = PhasedXZGate(axis_phase_exponent=0.2, x_exponent=x, z_exponent=0.3)
        u = gate._unitary_()
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)
        q = cirq.LineQubit(0)
        u_decomp = cirq.unitary(cirq.Circuit(gate._decompose_([q])))
        np.testing.assert_allclose(u, u_decomp, rtol=1e-09, atol=1e-12)

def test_qsc_r2_from_matrix_roundtrip_s6_6():
    """[O3] from_matrix(gate._unitary_()) reproduces the same unitary."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        a = rng.uniform(-1, 1)
        x = rng.uniform(-1, 1)
        z = rng.uniform(-1, 1)
        gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        u = gate._unitary_()
        recovered = PhasedXZGate.from_matrix(u)
        u_rec = recovered._unitary_()
        overlap = abs(np.trace(u_rec.conj().T @ u)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_canonical_preserves_unitary_s6_7():
    """_canonical must preserve the unitary up to global phase."""
    rng = np.random.default_rng(7)
    for _ in range(8):
        a = rng.uniform(-3, 3)
        x = rng.uniform(-3, 3)
        z = rng.uniform(-3, 3)
        gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        canon = gate._canonical()
        u = gate._unitary_()
        u_c = canon._unitary_()
        overlap = abs(np.trace(u_c.conj().T @ u)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_canonical_xza_mod_2_identities_s6_8():
    assert _canonical_xza_mod_2(0.0, 0.5, 0.3) == (0.0, 0.5, 0.0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0 and z == 0.0 and np.isclose(a, 0.25)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert np.isclose(x, 0.5) and np.isclose(a, 1.0)
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert np.isclose(x, 0.5) and np.isclose(a, 1.0)

def test_qsc_r2_with_z_exponent_and_phase_by_s6_9():
    gate = PhasedXZGate(axis_phase_exponent=0.3, x_exponent=0.4, z_exponent=0.5)
    g2 = gate.with_z_exponent(0.9)
    assert g2.z_exponent == 0.9
    assert g2.x_exponent == 0.4
    assert g2.axis_phase_exponent == 0.3
    phased = gate._phase_by_(0.25, 0)
    assert np.isclose(phased.axis_phase_exponent, 0.3 + 0.5)
    assert phased.x_exponent == 0.4
    assert phased.z_exponent == 0.5

def test_qsc_r2_parameter_resolution_and_complex_rejection_s6_10():
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x_sym, z_exponent=0.25)
    assert gate._is_parameterized_()
    assert gate._parameter_names_() == {'x'}
    assert not gate._has_unitary_()
    assert gate._unitary_() is None
    resolved = cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 0.75}))
    assert not resolved._is_parameterized_()
    assert np.isclose(resolved.x_exponent, 0.75)
    assert resolved._has_unitary_()
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 0.5 + 0.5j}))

def test_qsc_r2_stabilizer_effect_and_canonical_clifford_s6_11():
    cliff = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.5, z_exponent=0.0)
    assert cliff._has_stabilizer_effect_()
    assert cliff.canonical_clifford() is not None
    non_cliff = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.37, z_exponent=0.0)
    assert not non_cliff._has_stabilizer_effect_()
    assert non_cliff.canonical_clifford() is None
    param = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=sympy.Symbol('x'), z_exponent=0.0)
    assert not param._has_stabilizer_effect_()
    assert param.canonical_clifford() is None

def test_qsc_r2_diagram_and_str_s6_12():
    gate = PhasedXZGate(axis_phase_exponent=0.3, x_exponent=0.4, z_exponent=0.5)
    info = cirq.circuit_diagram_info(gate)
    assert info.wire_symbols[0].startswith('PhXZ(')
    assert str(gate) == info.wire_symbols[0]

def test_qsc_r2_gate_action_on_superposition_states_s6_13():
    """[O4] Verify gate action on |+> and |+i> against explicit matrix."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    u = gate._unitary_()
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    plus_i = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    for psi in (plus, plus_i):
        out = u @ psi
        np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-09, atol=1e-12)
        q = cirq.LineQubit(0)
        circuit = cirq.Circuit(gate(q))
        sim = cirq.Simulator()
        result = sim.simulate(circuit, initial_state=psi)
        np.testing.assert_allclose(result.final_state_vector, out, rtol=1e-06, atol=1e-07)

def test_qsc_r2_num_qubits_and_has_unitary_s6_14():
    gate = PhasedXZGate(axis_phase_exponent=0.3, x_exponent=0.4, z_exponent=0.5)
    assert gate._num_qubits_() == 1
    assert gate.num_qubits() == 1
    assert gate._has_unitary_()
    assert cirq.has_unitary(gate)

# === Segment 7 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_qasm_roundtrip_through_circuit_s7_1():
    gate = PhasedXZGate(axis_phase_exponent=0.25, x_exponent=0.5, z_exponent=0.75)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate(q))
    qasm_str = circuit.to_qasm()
    assert 'u3(' in qasm_str or 'u(' in qasm_str
    assert 'q[0]' in qasm_str

def test_qsc_r2_pow_inverse_roundtrip_s7_2():
    """[O3] gate ** -1 must be the exact inverse of gate."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    inv = gate ** (-1)
    u = gate._unitary_()
    u_inv = inv._unitary_()
    np.testing.assert_allclose(u @ u_inv, np.eye(2), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(u_inv @ u, np.eye(2), rtol=1e-09, atol=1e-12)
    assert gate ** 1 is gate
    with pytest.raises(TypeError):
        _ = gate ** 2

def test_qsc_r2_from_zyz_angles_matches_zyz_exponents_s7_3():
    z0, y, z1 = (0.37, 0.73, 0.41)
    g_angles = PhasedXZGate.from_zyz_angles(z0 * np.pi, y * np.pi, z1 * np.pi)
    g_exps = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    np.testing.assert_allclose(g_angles.axis_phase_exponent, g_exps.axis_phase_exponent, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(g_angles.x_exponent, g_exps.x_exponent, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(g_angles.z_exponent, g_exps.z_exponent, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(g_angles._unitary_(), g_exps._unitary_(), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_expansion_all_keys_exact_s7_4():
    """[TDS-UNEXERCISED-KEYS] Exercise every Pauli key ('I','X','Y','Z') in
    PhasedXZGate._pauli_expansion_ and assert exact matrix/phase semantics."""
    gate = PhasedXZGate(axis_phase_exponent=0.3, x_exponent=0.7, z_exponent=0.4)
    expansion = gate._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'Missing Pauli key {key!r} in expansion'
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    u = gate._unitary_()
    np.testing.assert_allclose(reconstructed, u, rtol=1e-09, atol=1e-12)
    for key in ('I', 'X', 'Y', 'Z'):
        expected_coeff = np.trace(paulis[key].conj().T @ u) / 2.0
        np.testing.assert_allclose(expansion[key], expected_coeff, rtol=1e-09, atol=1e-12)
    total = sum((abs(expansion[k]) ** 2 for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(total, 1.0, rtol=1e-09, atol=1e-12)
