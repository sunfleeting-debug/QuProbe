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
