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
    """First-principles reference for Z^{-a} X^x Z^{a+z} (time order)."""

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)])

    def xpow(t):
        c = np.cos(np.pi * t / 2)
        s = -1j * np.sin(np.pi * t / 2)
        return np.array([[c, s], [s, c]], dtype=complex)
    return zpow(-a) @ xpow(x) @ zpow(a + z)

def _random_unitary_2x2(seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_pauli_expansion_reconstructs_unitary_s4_1():
    a, x, z = (0.37, 0.73, 0.19)
    g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    pe = cirq.pauli_expansion(g)
    paulis = {'I': np.eye(2), 'X': cirq.unitary(cirq.X), 'Y': cirq.unitary(cirq.Y), 'Z': cirq.unitary(cirq.Z)}
    recon = sum((pe[k] * paulis[k] for k in pe))
    u = cirq.unitary(g)
    np.testing.assert_allclose(recon, u, rtol=1e-06, atol=1e-07)
    assert any((abs(np.imag(pe[k])) > 1e-06 for k in pe))

def test_qsc_noobs_r1_canonical_preserves_unitary_s4_2():
    cases = [(-0.37, 0.73, 0.19), (0.37, -0.73, 0.19), (0.37, 2.73, 0.19), (0.37, 1.0, 0.19), (0.37, 0.73, 2.19), (0.37, 0.73, -1.81), (0.37, 0.0, 0.19)]
    for a, x, z in cases:
        g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        c = g._canonical()
        u = cirq.unitary(g)
        uc = cirq.unitary(c)
        overlap = abs(np.trace(u.conj().T @ uc)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_from_matrix_roundtrip_generic_unitary_s4_3():
    U = _random_unitary_2x2(seed=42)
    g = PhasedXZGate.from_matrix(U)
    u = cirq.unitary(g)
    overlap = abs(np.trace(U.conj().T @ u)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_resolve_complex_exponent_raises_s4_4():
    x = sympy.Symbol('x')
    g = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x, z_exponent=0.25)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, cirq.ParamResolver({'x': 0.5 + 0.5j}))

def test_qsc_noobs_r1_resolve_integer_exponent_converts_to_float_s4_5():
    x = sympy.Symbol('x')
    g = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=x, z_exponent=0.25)
    resolved = cirq.resolve_parameters(g, cirq.ParamResolver({'x': 1}))
    assert isinstance(resolved.x_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 1.0)

def test_qsc_noobs_r1_stabilizer_effect_and_canonical_clifford_s4_6():
    g_nc = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.19)
    assert not cirq.has_stabilizer_effect(g_nc)
    assert g_nc.canonical_clifford() is None
    g_c = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.5, z_exponent=0.0)
    assert cirq.has_stabilizer_effect(g_c)
    cc = g_c.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(cirq.unitary(cc), cirq.unitary(g_c), rtol=1e-06, atol=1e-07)
    g_p = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=sympy.Symbol('x'), z_exponent=0.0)
    assert not cirq.has_stabilizer_effect(g_p)

def test_qsc_noobs_r1_clifford_table_all_entries_are_stabilizer_s4_7():
    for x, z, a in _clifford_as_phasedzx_params():
        g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        assert cirq.has_stabilizer_effect(g), f'Failed for {(x, z, a)}'
        cc = g.canonical_clifford()
        assert cc is not None
        np.testing.assert_allclose(cirq.unitary(cc), cirq.unitary(g), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_diagram_str_repr_json_s4_8():
    a, x, z = (0.37, 0.73, 0.19)
    g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    s = str(g)
    assert 'PhXZ' in s
    assert 'a=' in s and 'x=' in s and ('z=' in s)
    r = repr(g)
    assert 'cirq.PhasedXZGate' in r
    g2 = eval(r, {'cirq': cirq})
    assert g2 == g
    d = cirq.to_json(g)
    g3 = cirq.read_json(json_text=d)
    assert g3 == g

def test_qsc_noobs_r1_num_qubits_and_has_unitary_s4_9():
    g = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.19)
    assert g.num_qubits() == 1
    assert cirq.has_unitary(g)
    assert g._num_qubits_() == 1

# === Segment 5 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _ref_unitary_s5(a, x, z):
    """First-principles reference for Z^{-a} X^x Z^{a+z} (time order)."""

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)])

    def xpow(t):
        c = np.cos(np.pi * t / 2)
        s = -1j * np.sin(np.pi * t / 2)
        return np.array([[c, s], [s, c]], dtype=complex)
    return zpow(-a) @ xpow(x) @ zpow(a + z)

def _random_unitary_2x2_s5(seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_unitary_equiv(u, ref, rtol=1e-06, atol=1e-07):
    """Assert two 2x2 unitaries agree up to global phase."""
    overlap = abs(np.trace(ref.conj().T @ u)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_noobs_r1_inverse_power_is_true_inverse_s5_1():
    a, x, z = (0.37, 0.73, 0.19)
    g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    ginv = g ** (-1)
    u = cirq.unitary(g)
    uinv = cirq.unitary(ginv)
    assert not np.allclose(u, uinv, atol=0.001)
    np.testing.assert_allclose(u @ uinv, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(uinv @ u, np.eye(2), rtol=1e-06, atol=1e-07)
    assert g ** 1 is g
    with pytest.raises(TypeError):
        _ = g ** 0.5

def test_qsc_noobs_r1_adjoint_equivariance_s5_2():
    a, x, z = (0.37, 0.73, 0.19)
    g = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    u = cirq.unitary(g)
    udag = cirq.unitary(cirq.inverse(g))
    np.testing.assert_allclose(udag, u.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _ref_unitary_s6(x, z, a):
    """Independent reference: Z^{-a} X^x Z^{a+z} in time order (matrix product)."""

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        c = math.cos(math.pi * t / 2)
        s = math.sin(math.pi * t / 2)
        return np.array([[c, 1j * s], [1j * s, c]], dtype=complex)
    return zpow(a + z) @ xpow(x) @ zpow(-a)

def test_qsc_noobs_r2_unitary_parameterized_returns_none_s6_1():
    """Covers _unitary_ line 190: parameterized gate has no unitary."""
    g = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.3, axis_phase_exponent=0.1)
    assert cirq.unitary(g, default=None) is None
    assert not cirq.has_unitary(g)

def test_qsc_noobs_r2_parameter_names_union_s6_2():
    """Covers _parameter_names_ line 237: union of names across all three exponents."""
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.parameter_names(g) == {'x', 'z', 'a'}
    g2 = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=a)
    assert cirq.parameter_names(g2) == {'x', 'a'}
    g3 = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert cirq.parameter_names(g3) == set()

def test_qsc_noobs_r2_decompose_matches_unitary_s6_3():
    """Decomposition Z^{-a} X^x Z^{a+z} reproduces the gate unitary."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.decompose_once(g.on(q)))
    u_decomp = cirq.unitary(circuit)
    u_gate = cirq.unitary(g)
    overlap = abs(np.trace(u_decomp.conj().T @ u_gate)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_inverse_roundtrip_s6_4():
    """g ** -1 is the inverse: U(g) @ U(g^-1) == I up to global phase."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    g_inv = g ** (-1)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    prod = u @ u_inv
    overlap = abs(np.trace(prod)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    assert g ** 1 is g

def test_qsc_noobs_r2_from_matrix_roundtrip_s6_5():
    """from_matrix(gate unitary) recovers an equivalent gate."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    u = cirq.unitary(g)
    g2 = PhasedXZGate.from_matrix(u)
    u2 = cirq.unitary(g2)
    overlap = abs(np.trace(u2.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_canonical_preserves_unitary_s6_6():
    """_canonical() must not change the gate's unitary (up to global phase)."""
    rng = np.random.default_rng(7)
    for _ in range(6):
        x, z, a = rng.uniform(-3.0, 3.0, size=3)
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = g._canonical()
        u = cirq.unitary(g)
        uc = cirq.unitary(c)
        overlap = abs(np.trace(uc.conj().T @ u)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_expansion_matches_unitary_s6_7():
    """Pauli expansion reconstructs the gate unitary."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    expansion = g._pauli_expansion_()
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[k] * paulis[k] for k in expansion))
    u = cirq.unitary(g)
    np.testing.assert_allclose(reconstructed, u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phase_by_shifts_axis_s6_8():
    """_phase_by_ adds 2*phase_turns to axis_phase_exponent."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    g2 = g._phase_by_(0.15, 0)
    assert g2.x_exponent == g.x_exponent
    assert g2.z_exponent == g.z_exponent
    np.testing.assert_allclose(g2.axis_phase_exponent, 0.21 + 0.3, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_resolve_parameters_rejects_complex_s6_9():
    """Resolving to a complex exponent raises ValueError."""
    x = sympy.Symbol('x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.3, axis_phase_exponent=0.1)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, cirq.ParamResolver({'x': 0.5 + 0.5j}))

def test_qsc_noobs_r2_clifford_detection_and_canonical_s6_10():
    """Clifford gates are detected and canonical_clifford returns exact params."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.has_stabilizer_effect(g)
    c = g.canonical_clifford()
    assert c is not None
    assert c.x_exponent == 1.0 and c.z_exponent == 0.0 and (c.axis_phase_exponent == 0.0)
    g_nc = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    assert not cirq.has_stabilizer_effect(g_nc)
    assert g_nc.canonical_clifford() is None

def test_qsc_noobs_r2_canonical_xza_mod_2_identities_s6_11():
    """_canonical_xza_mod_2 normalizes exponents into canonical ranges."""
    assert _canonical_xza_mod_2(0.0, 0.3, 0.7) == (0.0, 0.3, 0.0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0 and z == 0.0
    np.testing.assert_allclose(a, 0.25, rtol=1e-09, atol=1e-12)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(a, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_with_z_exponent_preserves_others_s6_12():
    """with_z_exponent only changes z_exponent."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    g2 = g.with_z_exponent(0.9)
    assert g2.x_exponent == g.x_exponent
    assert g2.axis_phase_exponent == g.axis_phase_exponent
    assert g2.z_exponent == 0.9

def test_qsc_noobs_r2_from_zyz_angles_matches_unitary_s6_13():
    """from_zyz_angles produces a gate whose unitary matches ZYZ rotation."""
    z0, y, z1 = (0.37, 0.73, 0.21)
    g = PhasedXZGate.from_zyz_angles(z0, y, z1)
    u = cirq.unitary(g)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * t)]).astype(complex)

    def ypow(t):
        c = math.cos(t / 2)
        s = math.sin(t / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)
    ref = zpow(z1) @ ypow(y) @ zpow(z0)
    overlap = abs(np.trace(ref.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_json_roundtrip_s6_14():
    """JSON serialization round-trips the gate parameters."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    d = cirq.to_json(g)
    g2 = cirq.read_json(json_text=d)
    assert g2 == g
    np.testing.assert_allclose(cirq.unitary(g2), cirq.unitary(g), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_repr_and_str_s6_15():
    """repr and str reflect the gate parameters."""
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.21)
    r = repr(g)
    assert 'cirq.PhasedXZGate(' in r
    assert 'axis_phase_exponent=0.21' in r
    assert 'x_exponent=0.37' in r
    assert 'z_exponent=0.73' in r
    s = str(g)
    assert s.startswith('PhXZ(')
    assert 'a=0.21' in s and 'x=0.37' in s and ('z=0.73' in s)
