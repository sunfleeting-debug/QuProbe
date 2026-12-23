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

def _pauli_matrices():
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {'I': I, 'X': X, 'Y': Y, 'Z': Z}

def _reference_pauli_expansion(gate: PhasedXZGate):
    """First-principles Pauli expansion: c_P = Tr(P U) / 2 for each Pauli P."""
    U = gate._unitary_()
    paulis = _pauli_matrices()
    return {k: np.trace(P @ U) / 2.0 for k, P in paulis.items()}

def test_qsc_r1_pauli_expansion_all_keys_exact_values_s4_1():
    """[TDS-UNEXERCISED-KEYS] Exercise every key I, X, Y, Z with exact semantics."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    expansion = gate._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'Missing Pauli key {key!r}'
    ref = _reference_pauli_expansion(gate)
    for key in ('I', 'X', 'Y', 'Z'):
        got = expansion[key]
        np.testing.assert_allclose(got, ref[key], rtol=1e-09, atol=1e-10)
    paulis = _pauli_matrices()
    reconstructed = sum((expansion[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(reconstructed, gate._unitary_(), rtol=1e-09, atol=1e-10)

def test_qsc_r1_pauli_expansion_closed_form_matches_keys_s4_2():
    """Verify each key against the explicit closed-form formula in the source."""
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.29)
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    expansion = gate._pauli_expansion_()
    x_angle = np.pi * x_exp / 2
    z_angle = np.pi * z_exp / 2
    axis_angle = np.pi * a_exp
    phase = np.exp(1j * (x_angle + z_angle))
    cx, sx = (np.cos(x_angle), np.sin(x_angle))
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key, val in expected.items():
        np.testing.assert_allclose(expansion[key], val, rtol=1e-12, atol=1e-13)
        assert abs(np.imag(expansion[key])) > 1e-06 or abs(np.real(expansion[key])) > 1e-06

def test_qsc_r1_pauli_expansion_parameterized_returns_not_implemented_s4_3():
    """Parameterized gate must return NotImplemented from _pauli_expansion_."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r1_pauli_expansion_identity_and_pure_z_s4_4():
    """Boundary cases: identity gate and pure-Z gate give exact single-key expansions."""
    ident = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    exp_id = ident._pauli_expansion_()
    np.testing.assert_allclose(exp_id['I'], 1.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(exp_id['X'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(exp_id['Y'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(exp_id['Z'], 0.0 + 0j, atol=1e-12)
    zgate = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    exp_z = zgate._pauli_expansion_()
    np.testing.assert_allclose(exp_z['X'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(exp_z['Y'], 0.0 + 0j, atol=1e-12)
    phase = np.exp(1j * np.pi / 4)
    np.testing.assert_allclose(exp_z['I'], phase * np.cos(np.pi / 4), atol=1e-12)
    np.testing.assert_allclose(exp_z['Z'], -1j * phase * np.sin(np.pi / 4), atol=1e-12)

def test_qsc_r1_from_matrix_roundtrip_s4_5():
    """from_matrix must recover a gate whose unitary matches the input matrix."""
    rng = np.random.default_rng(42)
    Zmat = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Zmat)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = PhasedXZGate.from_matrix(U)
    U_rec = gate._unitary_()
    overlap = abs(np.trace(U.conj().T @ U_rec)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_canonical_preserves_unitary_and_is_idempotent_s4_6():
    """_canonical must preserve unitary up to global phase and be idempotent."""
    for x, z, a in [(0.37, 0.73, 0.29), (-0.4, 1.7, 2.3), (1.5, 0.2, 0.9), (0.0, 0.3, 0.7)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        canon = gate._canonical()
        U, Uc = (gate._unitary_(), canon._unitary_())
        overlap = abs(np.trace(U.conj().T @ Uc)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
        canon2 = canon._canonical()
        np.testing.assert_allclose(canon2.x_exponent, canon.x_exponent, atol=1e-12)
        np.testing.assert_allclose(canon2.z_exponent, canon.z_exponent, atol=1e-12)
        np.testing.assert_allclose(canon2.axis_phase_exponent, canon.axis_phase_exponent, atol=1e-12)

def test_qsc_r1_canonical_xza_mod_2_exact_s4_7():
    """_canonical_xza_mod_2 must produce exact canonical tuples."""
    assert _canonical_xza_mod_2(0.0, 0.5, 0.7) == (0.0, 0.5, 0.0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0 and z == 0.0 and (a == 0.25)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == 0.5 and a == 1.0
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == 0.5 and a == 1.0

def test_qsc_r1_phase_by_shifts_axis_phase_s4_8():
    """_phase_by_ must shift axis_phase_exponent by 2*phase_turns and preserve unitary."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    phased = gate._phase_by_(0.15, 0)
    np.testing.assert_allclose(phased.axis_phase_exponent, 0.29 + 0.3, atol=1e-12)
    np.testing.assert_allclose(phased.x_exponent, 0.37, atol=1e-12)
    np.testing.assert_allclose(phased.z_exponent, 0.73, atol=1e-12)
    U = gate._unitary_()
    Up = phased._unitary_()
    Z = np.diag([1.0, np.exp(1j * np.pi * 2 * 0.15)])
    np.testing.assert_allclose(Up, Z @ U @ Z.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r1_parameterization_and_resolution_s4_9():
    """Parameterized gates report names, resolve to floats, and reject complex values."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.25)
    assert gate._is_parameterized_()
    assert gate._parameter_names_() == {'x'}
    assert not gate._has_unitary_()
    assert gate._unitary_() is None
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'x': 0.37}), recursive=False)
    assert not resolved._is_parameterized_()
    np.testing.assert_allclose(resolved.x_exponent, 0.37, atol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.5, atol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.25, atol=1e-12)
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(cirq.ParamResolver({'x': 0.3 + 0.2j}), recursive=False)

def test_qsc_r1_clifford_detection_and_canonical_clifford_s4_10():
    """Clifford gates are detected; non-Clifford gates return None."""
    cliff = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cliff._has_stabilizer_effect_()
    assert cliff.canonical_clifford() is not None
    non_cliff = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert not non_cliff._has_stabilizer_effect_()
    assert non_cliff.canonical_clifford() is None
    param = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not param._has_stabilizer_effect_()
    assert param.canonical_clifford() is None

def test_qsc_r1_with_z_exponent_and_num_qubits_s4_11():
    """with_z_exponent replaces z only; num_qubits is 1."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert gate._num_qubits_() == 1
    assert gate.num_qubits() == 1
    g2 = gate.with_z_exponent(0.9)
    np.testing.assert_allclose(g2.z_exponent, 0.9, atol=1e-12)
    np.testing.assert_allclose(g2.x_exponent, 0.37, atol=1e-12)
    np.testing.assert_allclose(g2.axis_phase_exponent, 0.29, atol=1e-12)

# === Segment 5 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _pauli_matrices_s5():
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {'I': I, 'X': X, 'Y': Y, 'Z': Z}

def _reference_pauli_expansion_s5(gate: PhasedXZGate):
    """First-principles Pauli expansion: c_P = Tr(P U) / 2 for each Pauli P."""
    U = gate._unitary_()
    paulis = _pauli_matrices_s5()
    return {k: np.trace(P @ U) / 2.0 for k, P in paulis.items()}

def test_qsc_r1_power_inverse_roundtrip_s5_1():
    """g ** -1 must be the exact inverse of g; g ** 1 is identity."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert gate ** 1 is gate
    inv = gate ** (-1)
    U = gate._unitary_()
    Uinv = inv._unitary_()
    np.testing.assert_allclose(Uinv @ U, np.eye(2), rtol=1e-09, atol=1e-10)
    with pytest.raises(TypeError):
        _ = gate ** 0.5

def test_qsc_r1_decompose_and_qasm_s5_2():
    """_decompose_ yields Z^-a, X^x, Z^(a+z); qasm emits a valid string."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    q = cirq.LineQubit(0)
    ops_list = list(gate._decompose_([q]))
    assert len(ops_list) == 3
    circuit = cirq.Circuit(ops_list)
    U_dec = cirq.unitary(circuit)
    U_gate = gate._unitary_()
    overlap = abs(np.trace(U_gate.conj().T @ U_dec)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    qasm = cirq.qasm(gate, args=cirq.QasmArgs(qubit_id_map={q: 'q[0]'}), qubits=(q,))
    assert isinstance(qasm, str) and len(qasm) > 0

def test_qsc_r1_pauli_expansion_all_keys_s5_3():
    """Exercise every Pauli key ('I','X','Y','Z') in _pauli_expansion_ with exact values."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    expansion = gate._pauli_expansion_()
    ref = _reference_pauli_expansion_s5(gate)
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'missing Pauli key {key!r}'
        coeff = expansion[key]
        np.testing.assert_allclose(coeff, ref[key], rtol=1e-09, atol=1e-10)
    paulis = _pauli_matrices_s5()
    U_reconstructed = sum((expansion[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(U_reconstructed, gate._unitary_(), rtol=1e-09, atol=1e-10)
    for key, P in paulis.items():
        expected = np.trace(P @ gate._unitary_()) / 2.0
        np.testing.assert_allclose(expansion[key], expected, rtol=1e-09, atol=1e-10)

# === Segment 6 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_PAULIS = {'I': _I, 'X': _X, 'Y': _Y, 'Z': _Z}

def _pauli_expansion_matrix(lin_dict):
    """Reconstruct the 2x2 matrix from a LinearDict over I,X,Y,Z."""
    out = np.zeros((2, 2), dtype=complex)
    for key, coeff in lin_dict.items():
        out = out + complex(coeff) * _PAULIS[key]
    return out

def _reference_phased_xz_unitary(a, x, z):
    """Independent first-principles reference: Z^{-a} X^x Z^{a} Z^{z} (time order).

    In matrix multiplication order (rightmost applied first):
        U = Z^{-a} @ X^x @ Z^{a} @ Z^{z}
    where Z^t = diag(1, exp(i*pi*t)) and X^x = exp(i*pi*x/2 * X).
    """
    zpow = lambda t: np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)
    xpow = np.cos(np.pi * x / 2) * _I + 1j * np.sin(np.pi * x / 2) * _X
    return zpow(-a) @ xpow @ zpow(a) @ zpow(z)

def test_qsc_r2_pauli_expansion_all_keys_exact_values_s6_1():
    """Exercise every key I/X/Y/Z of _pauli_expansion_ and assert exact semantics."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    expansion = gate._pauli_expansion_()
    assert isinstance(expansion, cirq.LinearDict)
    keys = set(expansion.keys())
    assert keys == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx, sx = (np.cos(x_angle), np.sin(x_angle))
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key in ('I', 'X', 'Y', 'Z'):
        val = expansion[key]
        assert isinstance(val, (complex, np.complexfloating, float, np.floating))
        np.testing.assert_allclose(val, expected[key], rtol=1e-12, atol=1e-12)
    for key in ('I', 'X', 'Y', 'Z'):
        assert abs(expansion[key]) > 0.001
    reconstructed = _pauli_expansion_matrix(expansion)
    np.testing.assert_allclose(reconstructed, gate._unitary_(), rtol=1e-10, atol=1e-10)

def test_qsc_r2_pauli_expansion_parameterized_returns_not_implemented_s6_2():
    """Parameterized gate must return NotImplemented from _pauli_expansion_."""
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=sympy.Symbol('x'), z_exponent=0.25)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r2_stabilizer_and_canonical_clifford_s6_3():
    """Clifford detection and canonical_clifford behavior."""
    cliff = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.5, z_exponent=0.5)
    assert cliff._has_stabilizer_effect_() is True
    canon = cliff.canonical_clifford()
    assert canon is not None
    np.testing.assert_allclose(canon._unitary_(), cliff._unitary_(), rtol=1e-10, atol=1e-10)
    non_cliff = PhasedXZGate(axis_phase_exponent=0.37, x_exponent=0.73, z_exponent=0.41)
    assert non_cliff._has_stabilizer_effect_() is False
    assert non_cliff.canonical_clifford() is None
    param = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=sympy.Symbol('x'), z_exponent=0.0)
    assert param._has_stabilizer_effect_() is False

def test_qsc_r2_clifford_params_set_contains_identity_and_z_s6_4():
    """Sanity-check the cached Clifford parameter set."""
    params = _clifford_as_phasedzx_params()
    assert (0.0, 0.0, 0.0) in params
    assert (0.0, 1.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params
    assert len(params) == 28

# === Segment 7 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_PAULIS = {'I': _I, 'X': _X, 'Y': _Y, 'Z': _Z}

def _pauli_expansion_matrix_s7(lin_dict):
    """Reconstruct the 2x2 matrix from a LinearDict over I,X,Y,Z."""
    out = np.zeros((2, 2), dtype=complex)
    for key, coeff in lin_dict.items():
        out = out + complex(coeff) * _PAULIS[key]
    return out

def _reference_phased_xz_unitary_s7(a, x, z):
    """Independent first-principles reference: Z^{-a} X^x Z^{a} Z^{z} (time order).

    In matrix multiplication order (rightmost applied first):
        U = Z^{-a} @ X^x @ Z^{a} @ Z^{z}
    where Z^t = diag(1, exp(i*pi*t)) and X^x = exp(i*pi*x/2 * X).
    """
    zpow = lambda t: np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)
    xpow = np.cos(np.pi * x / 2) * _I + 1j * np.sin(np.pi * x / 2) * _X
    return zpow(-a) @ xpow @ zpow(a) @ zpow(z)

def _assert_equivalent_up_to_global_phase(u, ref, rtol=1e-08, atol=1e-08):
    """Assert two 2x2 unitaries agree up to a global phase (gauge-invariant)."""
    u = np.asarray(u, dtype=complex)
    ref = np.asarray(ref, dtype=complex)
    overlap = abs(np.trace(ref.conj().T @ u)) / u.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)
    idx = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    phase = u[idx] / ref[idx]
    np.testing.assert_allclose(np.abs(phase), 1.0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(u, phase * ref, rtol=rtol, atol=atol)

def test_qsc_r2_pauli_expansion_identity_and_pure_z_boundaries_s7_1():
    """Boundary cases: identity gate and pure-Z gate exercise degenerate keys."""
    ident = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.0)
    exp_id = ident._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        val = complex(exp_id[key]) if key in exp_id else 0.0
        if key == 'I':
            np.testing.assert_allclose(val, 1.0, rtol=1e-12, atol=1e-12)
        else:
            np.testing.assert_allclose(val, 0.0, atol=1e-12)
    np.testing.assert_allclose(_pauli_expansion_matrix_s7(exp_id), _I, atol=1e-12)
    zgate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.5)
    exp_z = zgate._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        _ = complex(exp_z[key]) if key in exp_z else 0.0
    np.testing.assert_allclose(_pauli_expansion_matrix_s7(exp_z), np.diag([1.0, 1j]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_inverse_power_roundtrip_s7_2():
    """g ** -1 must be the exact inverse of g (O3 round-trip inversion)."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    inv = gate ** (-1)
    assert isinstance(inv, PhasedXZGate)
    u = gate._unitary_()
    u_inv = inv._unitary_()
    np.testing.assert_allclose(u_inv @ u, _I, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(u @ u_inv, _I, rtol=1e-10, atol=1e-10)
    assert gate ** 1 is gate
    try:
        result = gate ** 2
    except TypeError:
        result = NotImplemented
    assert result is NotImplemented

def test_qsc_r2_from_matrix_roundtrip_s7_3():
    """from_matrix(gate._unitary_()) must reproduce the same unitary (O3)."""
    rng = np.random.default_rng(7)
    for _ in range(5):
        a, x, z = rng.uniform(-1.5, 1.5, size=3)
        gate = PhasedXZGate(axis_phase_exponent=float(a), x_exponent=float(x), z_exponent=float(z))
        u = gate._unitary_()
        recovered = PhasedXZGate.from_matrix(u)
        _assert_equivalent_up_to_global_phase(recovered._unitary_(), u, rtol=1e-08, atol=1e-08)
