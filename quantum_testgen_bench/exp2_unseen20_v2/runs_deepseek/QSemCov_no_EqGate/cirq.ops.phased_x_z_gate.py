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

def test_qsc_r1_pauli_expansion_all_keys_exact_s4_1():
    x = 0.37
    z = 0.73
    a = 0.29
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    pe = g._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in pe
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    ref = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(pe[key], ref[key], rtol=1e-09, atol=1e-12)
    assert abs(pe['X'].imag) > 1e-06 or abs(pe['Y'].imag) > 1e-06

def test_qsc_r1_pauli_expansion_matches_unitary_trace_s4_2():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(g)
    pe = g._pauli_expansion_()
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for key, p in paulis.items():
        coeff = np.trace(p @ u) / 2
        np.testing.assert_allclose(pe[key], coeff, rtol=1e-09, atol=1e-12)

def test_qsc_r1_pauli_expansion_parameterized_returns_notimplemented_s4_3():
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=0.2)
    assert g._pauli_expansion_() is NotImplemented

def test_qsc_r1_unitary_exact_complex_entries_s4_4():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(g)
    cpxh = 1j ** x
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]], dtype=complex)
    np.testing.assert_allclose(u, ref, rtol=1e-09, atol=1e-12)
    assert abs(u[0, 0].imag) > 1e-06
    assert abs(u[1, 0].imag) > 1e-06

def test_qsc_r1_unitary_half_integer_x_branch_s4_5():
    x, z, a = (0.5, 0.3, 0.2)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(g)
    ucx = 0.5 + 0.5j * (-1) ** math.floor(x)
    usx = ucx.conjugate()
    ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]], dtype=complex)
    np.testing.assert_allclose(u, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r1_unitary_is_unitary_and_matches_decomposition_s4_6():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)
    q = cirq.LineQubit(0)
    circ = cirq.Circuit(g._decompose_([q]))
    u_dec = cirq.unitary(circ)
    overlap = abs(np.trace(u_dec.conj().T @ u)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_pow_inverse_is_true_inverse_s4_7():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    g_inv = g ** (-1)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(u @ u_inv, np.eye(2), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(u_inv @ u, np.eye(2), rtol=1e-09, atol=1e-12)
    assert not np.allclose(u_inv, np.eye(2), atol=1e-06)
    ref = PhasedXZGate(x_exponent=-x, z_exponent=-z, axis_phase_exponent=z + a)
    np.testing.assert_allclose(u_inv, cirq.unitary(ref), rtol=1e-09, atol=1e-12)

def test_qsc_r1_pow_one_returns_self_s4_8():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert g ** 1 is g

def test_qsc_r1_from_matrix_roundtrip_generic_unitary_s4_9():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    g = PhasedXZGate.from_matrix(U)
    u_rec = cirq.unitary(g)
    overlap = abs(np.trace(u_rec.conj().T @ U)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_from_zyz_angles_exact_s4_10():
    z0, y, z1 = (0.3, 0.7, 0.4)
    g = PhasedXZGate.from_zyz_angles(z0 * np.pi, y * np.pi, z1 * np.pi)
    assert g.x_exponent == pytest.approx(y)
    assert g.z_exponent == pytest.approx(z0 + z1)
    assert g.axis_phase_exponent == pytest.approx(-z0 + 0.5)

def test_qsc_r1_from_zyz_exponents_exact_s4_11():
    z0, y, z1 = (0.3, 0.7, 0.4)
    g = PhasedXZGate.from_zyz_exponents(z0=z0, y=y, z1=z1)
    assert g.x_exponent == pytest.approx(y)
    assert g.z_exponent == pytest.approx(z0 + z1)
    assert g.axis_phase_exponent == pytest.approx(-z0 + 0.5)

def test_qsc_r1_canonical_xza_mod_2_exact_s4_12():
    x, z, a = _canonical_xza_mod_2(-0.3, 0.4, 0.2)
    assert x == pytest.approx(0.3)
    assert a == pytest.approx(1.2)
    x, z, a = _canonical_xza_mod_2(0.0, 0.4, 0.2)
    assert x == 0.0
    assert a == 0.0
    x, z, a = _canonical_xza_mod_2(1.3, 0.4, 0.2)
    assert x == pytest.approx(0.7)
    assert a == pytest.approx(1.2)
    x, z, a = _canonical_xza_mod_2(1.0, 0.4, 0.2)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.4)

def test_qsc_r1_value_equality_parameterized_s4_13():
    s = sympy.Symbol('x')
    g1 = PhasedXZGate(x_exponent=s, z_exponent=0.4, axis_phase_exponent=0.2)
    g2 = PhasedXZGate(x_exponent=s, z_exponent=0.4, axis_phase_exponent=0.2)
    assert g1 == g2
    g3 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.2)
    assert g1 != g3

def test_qsc_r1_with_z_exponent_exact_s4_14():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    g2 = g.with_z_exponent(0.9)
    assert g2.x_exponent == 0.37
    assert g2.z_exponent == 0.9
    assert g2.axis_phase_exponent == 0.29

def test_qsc_r1_phase_by_exact_s4_15():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    g2 = g._phase_by_(0.1, 0)
    assert g2.x_exponent == 0.37
    assert g2.z_exponent == 0.73
    assert g2.axis_phase_exponent == pytest.approx(0.29 + 0.2)

def test_qsc_r1_resolve_parameters_exact_s4_16():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.4, axis_phase_exponent=0.2)
    r = cirq.ParamResolver({'x': 0.7})
    g2 = cirq.resolve_parameters(g, r)
    assert g2.x_exponent == pytest.approx(0.7)
    assert g2.z_exponent == pytest.approx(0.4)
    assert g2.axis_phase_exponent == pytest.approx(0.2)

def test_qsc_r1_resolve_parameters_complex_raises_s4_17():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.4, axis_phase_exponent=0.2)
    r = cirq.ParamResolver({'x': 0.7 + 0.3j})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, r)

def test_qsc_r1_has_stabilizer_effect_and_canonical_clifford_s4_18():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    c = g.canonical_clifford()
    assert c is not None
    assert c.x_exponent == 0.5
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == 0.0
    g2 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert not g2._has_stabilizer_effect_()
    assert g2.canonical_clifford() is None

def test_qsc_r1_canonical_clifford_rounds_s4_19():
    g = PhasedXZGate(x_exponent=0.5 + 1e-09, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c.x_exponent == 0.5

def test_qsc_r1_diagram_and_repr_s4_20():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols[0] == 'PhXZ(a=0.29,x=0.37,z=0.73)'
    assert str(g) == 'PhXZ(a=0.29,x=0.37,z=0.73)'
    r = repr(g)
    assert 'cirq.PhasedXZGate' in r
    assert 'axis_phase_exponent=0.29' in r
    assert 'x_exponent=0.37' in r
    assert 'z_exponent=0.73' in r

def test_qsc_r1_json_roundtrip_s4_21():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.37
    assert d['z_exponent'] == 0.73
    assert d['axis_phase_exponent'] == 0.29
    g2 = cirq.PhasedXZGate(**d)
    assert g == g2

def test_qsc_r1_parameterization_protocols_s4_22():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.4, axis_phase_exponent=0.2)
    assert g._is_parameterized_()
    assert g._parameter_names_() == {'x'}
    assert not g._has_unitary_()
    assert cirq.unitary(g, default=None) is None
    g2 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert not g2._is_parameterized_()
    assert g2._parameter_names_() == set()
    assert g2._has_unitary_()

def test_qsc_r1_num_qubits_s4_23():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert g._num_qubits_() == 1
    assert g.num_qubits() == 1

def test_qsc_r1_clifford_params_exact_s4_24():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.25) in params
    assert (0.37, 0.73, 0.29) not in params
    assert _clifford_as_phasedzx_params() is params

def test_qsc_r1_unitary_covariance_under_conjugation_s4_25():
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    u = cirq.unitary(g)
    u_conj = V @ u @ V.conj().T
    np.testing.assert_allclose(u_conj @ u_conj.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)
    assert abs(np.linalg.det(u_conj)) == pytest.approx(1.0, abs=1e-09)

def test_qsc_r1_unitary_adjoint_equivariance_s4_26():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    u = cirq.unitary(g)
    g_inv = g ** (-1)
    u_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-09, atol=1e-12)

@pytest.mark.parametrize('x,z,a', [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (0.37, 0.73, 0.29), (0.5, 0.3, 0.2), (1.3, 0.4, 0.2)])
def test_qsc_r1_unitary_matches_decomposition_s4_27(x, z, a):
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = cirq.unitary(g)
    q = cirq.LineQubit(0)
    circ = cirq.Circuit(g._decompose_([q]))
    u_dec = cirq.unitary(circ)
    overlap = abs(np.trace(u_dec.conj().T @ u)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-09, atol=1e-12)

# === Segment 5 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_value_equality_canonical_s5_1():
    g1 = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.2)
    g2 = PhasedXZGate(x_exponent=0.3 + 2, z_exponent=0.4, axis_phase_exponent=0.2)
    assert g1 != g2
    g3 = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.2 + 2)
    assert g1 != g3
    g4 = PhasedXZGate(x_exponent=0.3, z_exponent=0.4 + 2, axis_phase_exponent=0.2)
    assert g1 != g4
    g5 = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.2)
    assert g1 == g5
    np.testing.assert_allclose(cirq.unitary(g1), cirq.unitary(g2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(cirq.unitary(g1), cirq.unitary(g3), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(cirq.unitary(g1), cirq.unitary(g4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qasm_exact_s5_2():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    qasm = cirq.qasm(g, args=args, qubits=(q,))
    assert 'u3' in qasm
    import re
    nums = re.findall('[-+]?\\d*\\.?\\d+(?:e[-+]?\\d+)?', qasm)
    nums = [float(n) for n in nums]
    theta = 0.37
    phi = 0.73 + 0.29 - 0.5
    lmda = 0.5 - 0.29
    assert any((abs(n - theta) < 1e-06 for n in nums))
    assert any((abs(n - lmda) < 1e-06 for n in nums))
    assert any((abs(n - phi) < 1e-06 for n in nums))

# === Segment 6 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_all_keys_exact_s6_1():
    """Exercise every key of _pauli_expansion_ and verify exact values."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    pe = g._pauli_expansion_()
    assert set(pe.keys()) == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * 0.37 / 2
    z_angle = np.pi * 0.73 / 2
    axis_angle = np.pi * 0.21
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for k, v in expected.items():
        np.testing.assert_allclose(pe[k], v, rtol=1e-12, atol=1e-12)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U_from_pauli = pe['I'] * I + pe['X'] * X + pe['Y'] * Y + pe['Z'] * Z
    U_direct = cirq.unitary(g)
    np.testing.assert_allclose(U_from_pauli, U_direct, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_expansion_x_gate_s6_2():
    """X gate (x=1, z=0, a=0): I and X keys nonzero, Y and Z zero."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = g._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pe['X'], 1.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], 0.0 + 0j, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_expansion_z_gate_s6_3():
    """Z gate (x=0, z=1, a=0): I and Z keys nonzero, X and Y zero."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = g._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], 1.0 + 0j, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_expansion_y_gate_s6_4():
    """Y gate (x=1, z=0, a=0.5): Y key nonzero."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)
    pe = g._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], 1.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], 0.0 + 0j, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s6_5():
    """Parameterized gate returns NotImplemented from _pauli_expansion_."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._pauli_expansion_() is NotImplemented

def test_qsc_r2_unitary_matches_decomposition_s6_6():
    """Unitary must equal the product of the decomposition Z^-a X^x Z^(a+z)."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    U = cirq.unitary(g)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g._decompose_([q]))
    U_decomp = cirq.unitary(circuit)
    np.testing.assert_allclose(U, U_decomp, rtol=1e-10, atol=1e-10)

def test_qsc_r2_from_matrix_roundtrip_s6_7():
    """from_matrix(unitary(g)) must reproduce g's unitary."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    U = cirq.unitary(g)
    g2 = PhasedXZGate.from_matrix(U)
    U2 = cirq.unitary(g2)
    np.testing.assert_allclose(U, U2, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pow_inverse_s6_8():
    """g ** -1 must be the inverse of g."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    g_inv = g ** (-1)
    U = cirq.unitary(g)
    U_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(U @ U_inv, np.eye(2), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(U_inv @ U, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_pow_identity_s6_9():
    """g ** 1 must be g itself."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert g ** 1 is g

def test_qsc_r2_phase_by_shifts_axis_s6_10():
    """_phase_by_ must shift axis_phase_exponent by 2*phase_turns."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    g2 = g._phase_by_(0.15, 0)
    assert g2.x_exponent == 0.37
    assert g2.z_exponent == 0.73
    np.testing.assert_allclose(g2.axis_phase_exponent, 0.21 + 0.3, rtol=1e-12, atol=1e-12)

def test_qsc_r2_with_z_exponent_s6_11():
    """with_z_exponent must preserve x and axis, replace z."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    g2 = g.with_z_exponent(0.9)
    assert g2.x_exponent == 0.37
    assert g2.axis_phase_exponent == 0.21
    assert g2.z_exponent == 0.9

def test_qsc_r2_canonical_idempotent_s6_12():
    """_canonical must be idempotent."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    c1 = g._canonical()
    c2 = c1._canonical()
    np.testing.assert_allclose(c1.x_exponent, c2.x_exponent, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c1.z_exponent, c2.z_exponent, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c1.axis_phase_exponent, c2.axis_phase_exponent, rtol=1e-12, atol=1e-12)

def test_qsc_r2_canonical_preserves_unitary_s6_13():
    """_canonical must preserve the unitary up to global phase."""
    for x, z, a in [(0.37, 0.73, 0.21), (-0.4, 1.3, -0.7), (2.5, 0.3, 0.9), (1.0, 0.5, 0.25)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = g._canonical()
        U = cirq.unitary(g)
        Uc = cirq.unitary(c)
        overlap = abs(np.trace(U.conj().T @ Uc)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_r2_canonical_xza_mod_2_exact_s6_14():
    """_canonical_xza_mod_2 must produce exact expected values."""
    assert _canonical_xza_mod_2(0.0, 0.5, 0.3) == (0.0, 0.5, 0.0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    np.testing.assert_allclose(x, 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(z, 0.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a, 0.25, rtol=1e-12, atol=1e-12)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a, 1.0, rtol=1e-12, atol=1e-12)
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_has_stabilizer_effect_clifford_s6_15():
    """Clifford gates must report stabilizer effect True."""
    for x, z, a in [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.5, 0.5)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert g._has_stabilizer_effect_() is True

def test_qsc_r2_has_stabilizer_effect_non_clifford_s6_16():
    """Non-Clifford gates must report stabilizer effect False."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert g._has_stabilizer_effect_() is False

def test_qsc_r2_has_stabilizer_effect_parameterized_s6_17():
    """Parameterized gate must report stabilizer effect False."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is False

def test_qsc_r2_canonical_clifford_returns_exact_s6_18():
    """canonical_clifford must return exact Clifford gate for near-Clifford input."""
    g = PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c.x_exponent == 0.5
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == 0.0

def test_qsc_r2_canonical_clifford_returns_none_s6_19():
    """canonical_clifford must return None for non-Clifford gate."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert g.canonical_clifford() is None

def test_qsc_r2_canonical_clifford_returns_self_s6_20():
    """canonical_clifford must return self if already exact Clifford."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is g

def test_qsc_r2_resolve_parameters_exact_s6_21():
    """_resolve_parameters_ must substitute symbols exactly."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    resolver = cirq.ParamResolver({'x': 0.37, 'z': 0.73, 'a': 0.21})
    g2 = g._resolve_parameters_(resolver, recursive=False)
    assert g2.x_exponent == 0.37
    assert g2.z_exponent == 0.73
    assert g2.axis_phase_exponent == 0.21

def test_qsc_r2_resolve_parameters_complex_raises_s6_22():
    """_resolve_parameters_ must raise ValueError for complex exponents."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({'x': 1 + 2j})
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(resolver, recursive=False)

def test_qsc_r2_parameter_names_s6_23():
    """_parameter_names_ must return the union of all symbol names."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    assert g._parameter_names_() == {'x', 'z', 'a'}

def test_qsc_r2_is_parameterized_s6_24():
    """_is_parameterized_ must detect symbolic exponents."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._is_parameterized_() is True
    g2 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert g2._is_parameterized_() is False

def test_qsc_r2_has_unitary_s6_25():
    """_has_unitary_ must be False for parameterized, True otherwise."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_unitary_() is False
    g2 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert g2._has_unitary_() is True

def test_qsc_r2_unitary_parameterized_returns_none_s6_26():
    """_unitary_ must return None for parameterized gate."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._unitary_() is None

def test_qsc_r2_unitary_half_x_exponent_s6_27():
    """_unitary_ must handle x % 1 == 0.5 branch exactly."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    U = cirq.unitary(g)
    ucx = 0.5 + 0.5j
    usx = ucx.conjugate()
    expected = np.array([[ucx, usx], [usx, ucx]])
    np.testing.assert_allclose(U, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_unitary_general_x_exponent_s6_28():
    """_unitary_ must handle general x branch exactly."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.0, axis_phase_exponent=0.0)
    U = cirq.unitary(g)
    cpxh = 1j ** 0.37
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    expected = np.array([[ucx, usx], [usx, ucx]])
    np.testing.assert_allclose(U, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_value_equality_parameterized_s6_29():
    """Parameterized gates compare by raw exponents."""
    g1 = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g1 == g2
    g3 = PhasedXZGate(x_exponent=sympy.Symbol('y'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g1 != g3

def test_qsc_r2_num_qubits_s6_30():
    """_num_qubits_ and num_qubits must both return 1."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert g._num_qubits_() == 1
    assert g.num_qubits() == 1

def test_qsc_r2_str_and_repr_s6_31():
    """__str__ and __repr__ must produce expected strings."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert str(g) == 'PhXZ(a=0.21,x=0.37,z=0.73)'
    r = repr(g)
    assert 'cirq.PhasedXZGate' in r
    assert 'axis_phase_exponent=0.21' in r
    assert 'x_exponent=0.37' in r
    assert 'z_exponent=0.73' in r

def test_qsc_r2_json_dict_s6_32():
    """_json_dict_ must contain the three exponents."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    d = g._json_dict_()
    assert d['axis_phase_exponent'] == 0.21
    assert d['x_exponent'] == 0.37
    assert d['z_exponent'] == 0.73

def test_qsc_r2_decompose_yields_three_ops_s6_33():
    """_decompose_ must yield exactly three operations."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    q = cirq.LineQubit(0)
    ops_list = list(g._decompose_([q]))
    assert len(ops_list) == 3

def test_qsc_r2_unitary_on_plus_state_s6_34():
    """Unitary action on |+> must match explicit matrix-vector product."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    U = cirq.unitary(g)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    result = U @ plus
    expected = U @ plus
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_unitary_on_plus_i_state_s6_35():
    """Unitary action on |+i> must preserve norm and match matrix product."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    U = cirq.unitary(g)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    result = U @ plus_i
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_unitary_is_unitary_s6_36():
    """Unitary must satisfy U @ U^dagger = I."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    U = cirq.unitary(g)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_clifford_set_contains_expected_s6_37():
    """_clifford_as_phasedzx_params must contain known Clifford params."""
    s = _clifford_as_phasedzx_params()
    assert (0.0, 0.0, 0.0) in s
    assert (0.5, 0.0, 0.0) in s
    assert (1.0, 0.0, 0.0) in s
    assert (0.5, 0.5, 0.5) in s
    assert len(s) == 28

def test_qsc_r2_from_zyz_exponents_exact_s6_38():
    """from_zyz_exponents must produce exact expected exponents."""
    g = PhasedXZGate.from_zyz_exponents(z0=0.3, y=0.7, z1=0.4)
    np.testing.assert_allclose(g.axis_phase_exponent, -0.3 + 0.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g.x_exponent, 0.7, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g.z_exponent, 0.3 + 0.4, rtol=1e-12, atol=1e-12)

def test_qsc_r2_value_equality_values_cls_s6_39():
    """_value_equality_values_cls_ must return the gate class."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert g._value_equality_values_cls_() is PhasedXZGate

def test_qsc_r2_value_equality_values_periodic_s6_40():
    """_value_equality_values_ must return PeriodicValue tuples for non-parameterized."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    vals = g._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert isinstance(v, cirq.PeriodicValue)
        assert v.period == 2

def test_qsc_r2_value_equality_values_parameterized_s6_41():
    """_value_equality_values_ must return raw exponents for parameterized."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    vals = g._value_equality_values_()
    assert vals == (sympy.Symbol('x'), 0.0, 0.0)

# === Segment 7 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_identity_gate_s7_1():
    """Identity gate: only I key nonzero, others exactly zero."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = g._pauli_expansion_()
    assert pe['I'] == 1.0 + 0j
    assert pe.get('X', 0.0) == 0.0
    assert pe.get('Y', 0.0) == 0.0
    assert pe.get('Z', 0.0) == 0.0
    a, x, z = (0.21, 0.37, 0.73)
    g2 = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    pe2 = g2._pauli_expansion_()
    assert set(pe2.keys()) == {'I', 'X', 'Y', 'Z'}
    U = cirq.unitary(g2)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U_recon = pe2['I'] * I + pe2['X'] * X + pe2['Y'] * Y + pe2['Z'] * Z
    np.testing.assert_allclose(U_recon, U, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pe2['I'], np.trace(U @ I) / 2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pe2['X'], np.trace(U @ X) / 2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pe2['Y'], np.trace(U @ Y) / 2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pe2['Z'], np.trace(U @ Z) / 2, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pow_unsupported_s7_2():
    """g ** 2 must raise TypeError (unsupported)."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    with pytest.raises(TypeError):
        _ = g ** 2

def test_qsc_r2_circuit_diagram_info_s7_3():
    """_circuit_diagram_info_ must produce the expected string."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    info = g._circuit_diagram_info_(cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT)
    if isinstance(info, str):
        assert info == 'PhXZ(a=0.21,x=0.37,z=0.73)'
    else:
        assert info.wire_symbols[0] == 'PhXZ(a=0.21,x=0.37,z=0.73)'
