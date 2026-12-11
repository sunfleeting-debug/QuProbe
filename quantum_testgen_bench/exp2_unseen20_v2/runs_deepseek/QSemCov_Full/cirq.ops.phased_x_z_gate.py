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
    x, z, a = (0.37, 0.73, 0.29)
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
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    recon = sum((pe[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(recon, g._unitary_(), rtol=1e-09, atol=1e-12)

def test_qsc_r1_pauli_expansion_parameterized_returns_notimplemented_s4_2():
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=0.2)
    assert g._pauli_expansion_() is NotImplemented

def test_qsc_r1_unitary_exact_complex_entries_s4_3():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = g._unitary_()
    cpxh = 1j ** x
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]], dtype=complex)
    np.testing.assert_allclose(u, ref, rtol=1e-09, atol=1e-12)
    assert abs(u[0, 1].imag) > 0.001
    assert abs(u[1, 0].imag) > 0.001
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r1_unitary_half_integer_x_branch_s4_4():
    x, z, a = (0.5, 0.3, 0.2)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = g._unitary_()
    ucx = 0.5 + 0.5j * (-1) ** math.floor(x)
    usx = ucx.conjugate()
    ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]], dtype=complex)
    np.testing.assert_allclose(u, ref, rtol=1e-09, atol=1e-12)
    assert abs(u[0, 0].imag) > 0.001

def test_qsc_r1_unitary_parameterized_returns_none_s4_5():
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=0.2)
    assert g._unitary_() is None
    assert g._has_unitary_() is False

def test_qsc_r1_phase_by_changes_axis_phase_s4_6():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    g2 = g._phase_by_(0.25, 0)
    assert g2.axis_phase_exponent == pytest.approx(a + 0.5)
    assert g2.x_exponent == x
    assert g2.z_exponent == z
    u1 = g._unitary_()
    u2 = g2._unitary_()
    assert not np.allclose(u1, u2, atol=1e-06)

def test_qsc_r1_decompose_exact_ops_s4_7():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    q = cirq.LineQubit(0)
    ops_list = list(g._decompose_([q]))
    assert len(ops_list) == 3
    assert ops_list[0] == cirq.Z(q) ** (-a)
    assert ops_list[1] == cirq.X(q) ** x
    assert ops_list[2] == cirq.Z(q) ** (a + z)
    u_dec = cirq.Circuit(ops_list).unitary(qubit_order=[q])
    u = g._unitary_()
    prod = u_dec.conj().T @ u
    prod_norm = prod / prod[0, 0]
    np.testing.assert_allclose(prod_norm, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r1_from_matrix_roundtrip_s4_8():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = g._unitary_()
    g2 = PhasedXZGate.from_matrix(u)
    u2 = g2._unitary_()
    prod = u2.conj().T @ u
    prod_norm = prod / prod[0, 0]
    np.testing.assert_allclose(prod_norm, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r1_with_z_exponent_s4_9():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    g2 = g.with_z_exponent(0.9)
    assert g2.z_exponent == 0.9
    assert g2.x_exponent == x
    assert g2.axis_phase_exponent == a
    assert not np.allclose(g._unitary_(), g2._unitary_(), atol=1e-06)

def test_qsc_r1_canonical_idempotent_and_unitary_preserving_s4_10():
    for x, z, a in [(0.37, 0.73, 0.29), (-0.4, 1.7, 0.3), (2.3, -0.5, 1.9), (1.0, 0.5, 0.25)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = g._canonical()
        c2 = c._canonical()
        assert c == c2
        u = g._unitary_()
        uc = c._unitary_()
        prod = uc.conj().T @ u
        prod_norm = prod / prod[0, 0]
        np.testing.assert_allclose(prod_norm, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r1_resolve_parameters_complex_raises_s4_11():
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=0.2)
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(cirq.ParamResolver({'x': 1 + 2j}), recursive=False)

def test_qsc_r1_resolve_parameters_real_ok_s4_12():
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=0.2)
    g2 = g._resolve_parameters_(cirq.ParamResolver({'x': 0.5}), recursive=False)
    assert g2.x_exponent == 0.5
    assert g2.z_exponent == 0.1
    assert g2.axis_phase_exponent == 0.2

def test_qsc_r1_diagram_and_repr_s4_13():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    info = g._circuit_diagram_info_(cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT)
    assert 'PhXZ' in info
    assert 'a=0.29' in info
    assert 'x=0.37' in info
    assert 'z=0.73' in info
    assert str(g) == info
    r = repr(g)
    assert 'cirq.PhasedXZGate' in r
    assert 'axis_phase_exponent=0.29' in r
    assert 'x_exponent=0.37' in r
    assert 'z_exponent=0.73' in r

def test_qsc_r1_json_dict_roundtrip_s4_14():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    d = g._json_dict_()
    assert d['x_exponent'] == x
    assert d['z_exponent'] == z
    assert d['axis_phase_exponent'] == a
    g2 = PhasedXZGate(**d)
    assert g2 == g

def test_qsc_r1_stabilizer_effect_and_canonical_clifford_s4_15():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    assert g._has_stabilizer_effect_() is True
    c = g.canonical_clifford()
    assert c is not None
    g2 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert g2._has_stabilizer_effect_() is False
    assert g2.canonical_clifford() is None
    g3 = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=0.2)
    assert g3._has_stabilizer_effect_() is False

def test_qsc_r1_num_qubits_s4_16():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert g._num_qubits_() == 1
    assert g.num_qubits() == 1

def test_qsc_r1_parameterization_s4_17():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert g._is_parameterized_() is False
    assert g._parameter_names_() == set()
    g2 = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=0.2)
    assert g2._is_parameterized_() is True
    assert g2._parameter_names_() == {'x'}

def test_qsc_r1_clifford_params_exact_s4_18():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.25) in params
    assert (1.0, 0.0, 1.75) in params
    assert (0.37, 0.73, 0.29) not in params
    assert _clifford_as_phasedzx_params() is params

def test_qsc_r1_noncommuting_composition_s4_19():
    g1 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    g2 = PhasedXZGate(x_exponent=0.11, z_exponent=0.53, axis_phase_exponent=0.41)
    u1 = g1._unitary_()
    u2 = g2._unitary_()
    comm = u1 @ u2 - u2 @ u1
    assert np.linalg.norm(comm) > 0.001
    q = cirq.LineQubit(0)
    circ = cirq.Circuit([g1(q), g2(q)])
    u_circ = circ.unitary(qubit_order=[q])
    prod = u_circ.conj().T @ (u2 @ u1)
    prod_norm = prod / prod[0, 0]
    np.testing.assert_allclose(prod_norm, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r1_adjoint_equivariance_s4_20():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = g._unitary_()
    u_inv = (g ** (-1))._unitary_()
    prod = u_inv.conj().T @ u.conj().T
    prod_norm = prod / prod[0, 0]
    np.testing.assert_allclose(prod_norm, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r1_density_matrix_evolution_s4_21():
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    u = g._unitary_()
    rho_out = u @ rho @ u.conj().T
    assert abs(np.trace(rho_out) - 1.0) < 1e-09
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-09, atol=1e-12)
    eigvals = np.linalg.eigvalsh(rho_out)
    assert np.all(eigvals > -1e-09)

def test_qsc_r1_from_matrix_random_unitary_s4_22():
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    g = PhasedXZGate.from_matrix(U)
    u = g._unitary_()
    prod = u.conj().T @ U
    prod_norm = prod / prod[0, 0]
    np.testing.assert_allclose(prod_norm, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r1_value_equality_values_cls_s4_23():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    cls = g._value_equality_values_cls_()
    assert cls is PhasedXZGate

def test_qsc_r1_value_equality_parameterized_s4_24():
    g1 = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=0.2)
    g2 = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=0.2)
    assert g1 == g2
    vals = g1._value_equality_values_()
    assert vals == (sympy.Symbol('x'), 0.1, 0.2)

# === Segment 5 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_pow_inverse_roundtrip_s5_1():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    g_inv = g ** (-1)
    u = g._unitary_()
    u_inv = g_inv._unitary_()
    prod = u_inv @ u
    prod_norm = prod / prod[0, 0]
    np.testing.assert_allclose(prod_norm, np.eye(2), rtol=1e-09, atol=1e-12)
    prod2 = u @ u_inv
    prod2_norm = prod2 / prod2[0, 0]
    np.testing.assert_allclose(prod2_norm, np.eye(2), rtol=1e-09, atol=1e-12)
    assert g ** 1 is g
    with pytest.raises(TypeError):
        _ = g ** 2

def test_qsc_r1_qasm_exact_s5_2():
    x, z, a = (0.37, 0.73, 0.29)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(g, args=cirq.QasmArgs(qubit_id_map={q: 'q[0]'}), qubits=(q,))
    assert 'u3' in qasm.lower() or 'U' in qasm
    lmda = 0.5 - a
    theta = x
    phi = z + a - 0.5
    qasm_gate = cirq.circuits.qasm_output.QasmUGate(lmda=lmda, theta=theta, phi=phi)
    u_qasm = cirq.unitary(qasm_gate)
    u = g._unitary_()
    prod = u_qasm.conj().T @ u
    prod_norm = prod / prod[0, 0]
    np.testing.assert_allclose(prod_norm, np.eye(2), rtol=1e-09, atol=1e-12)

# === Segment 6 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_all_keys_exact_s6_1():
    """Exercise every key of _pauli_expansion_ and verify exact values."""
    x, z, a = (0.37, 0.73, 0.21)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    ld = g._pauli_expansion_()
    assert set(ld.keys()) == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for k, v in expected.items():
        np.testing.assert_allclose(ld[k], v, rtol=1e-12, atol=1e-12)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U_from_pauli = ld['I'] * I + ld['X'] * X + ld['Y'] * Y + ld['Z'] * Z
    U_direct = cirq.unitary(g)
    np.testing.assert_allclose(U_from_pauli, U_direct, rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_expansion_pure_x_s6_2():
    """Pure X rotation: X key nonzero, Y and Z zero."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    ld = g._pauli_expansion_()
    x_angle = np.pi * 0.5 / 2
    phase = np.exp(1j * x_angle)
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    np.testing.assert_allclose(ld['I'], phase * cx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ld['X'], -1j * phase * sx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ld['Y'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ld['Z'], 0.0 + 0j, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_expansion_pure_z_s6_3():
    """Pure Z rotation: Z key nonzero, X and Y zero."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    ld = g._pauli_expansion_()
    z_angle = np.pi * 0.5 / 2
    phase = np.exp(1j * z_angle)
    np.testing.assert_allclose(ld['I'], phase * np.cos(z_angle), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ld['X'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ld['Y'], 0.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ld['Z'], -1j * phase * np.sin(z_angle), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s6_4():
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._pauli_expansion_() is NotImplemented

def test_qsc_r2_unitary_matches_decomposition_s6_5():
    """Unitary must equal the product of the decomposed Z, X, Z gates."""
    x, z, a = (0.37, 0.73, 0.21)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    U = cirq.unitary(g)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g._decompose_([q]))
    U_decomp = cirq.unitary(circuit)
    np.testing.assert_allclose(U, U_decomp, rtol=1e-10, atol=1e-10)

def test_qsc_r2_unitary_matches_explicit_formula_s6_6():
    """Compare _unitary_ against the explicit closed-form matrix."""
    x, z, a = (0.37, 0.73, 0.21)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    U = cirq.unitary(g)
    if x % 1 == 0.5:
        ucx = 0.5 + 0.5j * (-1) ** math.floor(x)
        usx = ucx.conjugate()
    else:
        cpxh = 1j ** x
        ucx = cpxh * cpxh.real
        usx = -1j * cpxh * cpxh.imag
    expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_unitary_is_unitary_s6_7():
    for x, z, a in [(0.37, 0.73, 0.21), (0.5, 0.0, 0.0), (1.0, 0.5, 0.25), (0.0, 0.0, 0.0)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        U = cirq.unitary(g)
        np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_pow_inverse_s6_8():
    """g ** -1 must be the inverse of g."""
    x, z, a = (0.37, 0.73, 0.21)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    g_inv = g ** (-1)
    U = cirq.unitary(g)
    U_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(U @ U_inv, np.eye(2), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(U_inv @ U, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_phase_by_shifts_axis_s6_9():
    """_phase_by_ should shift axis_phase_exponent by 2*phase_turns."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    g2 = g._phase_by_(0.25, 0)
    assert g2.x_exponent == g.x_exponent
    assert g2.z_exponent == g.z_exponent
    np.testing.assert_allclose(g2.axis_phase_exponent, 0.21 + 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r2_with_z_exponent_s6_10():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    g2 = g.with_z_exponent(0.9)
    assert g2.x_exponent == 0.37
    assert g2.axis_phase_exponent == 0.21
    assert g2.z_exponent == 0.9

def test_qsc_r2_canonical_idempotent_s6_11():
    """_canonical() applied twice equals applied once."""
    for x, z, a in [(0.37, 0.73, 0.21), (-0.5, 1.5, -0.3), (2.5, 3.7, 4.1), (1.0, 0.5, 0.25)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c1 = g._canonical()
        c2 = c1._canonical()
        np.testing.assert_allclose(c1.x_exponent, c2.x_exponent, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(c1.z_exponent, c2.z_exponent, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(c1.axis_phase_exponent, c2.axis_phase_exponent, rtol=1e-12, atol=1e-12)

def test_qsc_r2_canonical_preserves_unitary_s6_12():
    """Canonicalization must preserve the unitary up to global phase."""
    for x, z, a in [(0.37, 0.73, 0.21), (-0.5, 1.5, -0.3), (2.5, 3.7, 4.1)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = g._canonical()
        U = cirq.unitary(g)
        Uc = cirq.unitary(c)
        overlap = abs(np.trace(U.conj().T @ Uc)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r2_canonical_xza_mod_2_exact_s6_13():
    """Directly test _canonical_xza_mod_2 on known inputs."""
    assert _canonical_xza_mod_2(0.0, 0.5, 0.3) == (0.0, 0.5, 0.0)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a, 1.0, rtol=1e-12, atol=1e-12)
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a, 1.0, rtol=1e-12, atol=1e-12)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    np.testing.assert_allclose(x, 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(z, 0.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a, 0.25, rtol=1e-12, atol=1e-12)

def test_qsc_r2_value_equality_canonical_s6_14():
    """Gates differing by canonicalization should be equal."""
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=2.0, axis_phase_exponent=0.0)
    assert g1 == g2
    g3 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=2.0)
    assert g1 == g3

def test_qsc_r2_value_equality_parameterized_s6_15():
    """Parameterized gates compare by raw exponents."""
    s = sympy.Symbol('x')
    g1 = PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    g3 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g1 == g2
    assert g1 != g3

def test_qsc_r2_parameterized_behavior_s6_16():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._is_parameterized_()
    assert g._has_unitary_() is False
    assert g._unitary_() is None
    assert g._parameter_names_() == {'x'}

def test_qsc_r2_resolve_parameters_s6_17():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.0)
    resolved = cirq.resolve_parameters(g, {'x': 0.37})
    assert isinstance(resolved, PhasedXZGate)
    np.testing.assert_allclose(resolved.x_exponent, 0.37, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r2_resolve_parameters_complex_raises_s6_18():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'x': 1 + 2j})

def test_qsc_r2_resolve_parameters_int_to_float_s6_19():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.0, axis_phase_exponent=0.0)
    resolved = cirq.resolve_parameters(g, {'x': 1})
    assert isinstance(resolved.x_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_num_qubits_s6_20():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert g._num_qubits_() == 1
    assert g.num_qubits() == 1

def test_qsc_r2_has_stabilizer_effect_s6_21():
    assert PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)._has_stabilizer_effect_()
    assert PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)._has_stabilizer_effect_()
    assert not PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)._has_stabilizer_effect_()
    assert not PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)._has_stabilizer_effect_()

def test_qsc_r2_canonical_clifford_s6_22():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is g
    g2 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert g2.canonical_clifford() is None
    g3 = PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g3.canonical_clifford()
    assert c is not None
    np.testing.assert_allclose(c.x_exponent, 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r2_clifford_params_frozenset_s6_23():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params
    assert _clifford_as_phasedzx_params() is params

def test_qsc_r2_repr_and_str_s6_24():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    r = repr(g)
    assert 'cirq.PhasedXZGate' in r
    assert 'x_exponent=0.37' in r
    assert 'z_exponent=0.73' in r
    assert 'axis_phase_exponent=0.21' in r
    s = str(g)
    assert s.startswith('PhXZ(')
    assert 'a=0.21' in s
    assert 'x=0.37' in s
    assert 'z=0.73' in s

def test_qsc_r2_json_roundtrip_s6_25():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    d = g._json_dict_()
    assert d == {'axis_phase_exponent': 0.21, 'x_exponent': 0.37, 'z_exponent': 0.73}
    g2 = cirq.read_json(json_text=cirq.to_json(g))
    assert g2 == g

def test_qsc_r2_qasm_s6_26():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(cirq.Circuit(g(q)))
    assert 'u3' in qasm.lower() or 'u(' in qasm.lower()

def test_qsc_r2_circuit_diagram_info_s6_27():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols[0].startswith('PhXZ(')

def test_qsc_r2_equality_with_other_gate_types_s6_28():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g != cirq.X
    assert g != cirq.Z
    assert g != object()

def test_qsc_r2_hash_consistency_s6_29():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=2.0, axis_phase_exponent=0.0)
    assert g1 == g2
    assert hash(g1) == hash(g2)

def test_qsc_r2_pauli_expansion_consistency_with_unitary_s6_30():
    """For several gates, Pauli expansion must reconstruct the unitary."""
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    for x, z, a in [(0.37, 0.73, 0.21), (0.5, 0.0, 0.0), (1.0, 0.5, 0.25), (0.0, 0.0, 0.0)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        ld = g._pauli_expansion_()
        U_from_pauli = ld['I'] * I + ld['X'] * X + ld['Y'] * Y + ld['Z'] * Z
        U_direct = cirq.unitary(g)
        np.testing.assert_allclose(U_from_pauli, U_direct, rtol=1e-10, atol=1e-10)

def test_qsc_r2_decompose_yields_three_ops_s6_31():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    q = cirq.LineQubit(0)
    ops_list = list(g._decompose_([q]))
    assert len(ops_list) == 3
    assert isinstance(ops_list[0].gate, cirq.ZPowGate)
    np.testing.assert_allclose(ops_list[0].gate.exponent, -0.21, rtol=1e-12, atol=1e-12)
    assert isinstance(ops_list[1].gate, cirq.XPowGate)
    np.testing.assert_allclose(ops_list[1].gate.exponent, 0.37, rtol=1e-12, atol=1e-12)
    assert isinstance(ops_list[2].gate, cirq.ZPowGate)
    np.testing.assert_allclose(ops_list[2].gate.exponent, 0.21 + 0.73, rtol=1e-12, atol=1e-12)

def test_qsc_r2_from_matrix_identity_s6_32():
    g = PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
    U = cirq.unitary(g)
    np.testing.assert_allclose(U, np.eye(2), rtol=1e-08, atol=1e-08)

def test_qsc_r2_from_matrix_x_gate_s6_33():
    g = PhasedXZGate.from_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    U = cirq.unitary(g)
    overlap = abs(np.trace(np.array([[0, 1], [1, 0]]).conj().T @ U)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r2_from_zyz_exponents_s6_34():
    g = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.2, z1=0.3)
    np.testing.assert_allclose(g.axis_phase_exponent, -0.1 + 0.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g.x_exponent, 0.2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g.z_exponent, 0.1 + 0.3, rtol=1e-12, atol=1e-12)

def test_qsc_r2_phase_by_asserts_qubit_index_s6_35():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    with pytest.raises(AssertionError):
        g._phase_by_(0.25, 1)

def test_qsc_r2_value_equality_values_cls_s6_36():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    cls = g._value_equality_values_cls_()
    assert cls is PhasedXZGate

def test_qsc_r2_value_equality_values_periodic_s6_37():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    vals = g._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert isinstance(v, cirq.PeriodicValue)
        assert v.period == 2

def test_qsc_r2_value_equality_values_parameterized_s6_38():
    s = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=s, z_exponent=0.73, axis_phase_exponent=0.21)
    vals = g._value_equality_values_()
    assert vals == (s, 0.73, 0.21)
