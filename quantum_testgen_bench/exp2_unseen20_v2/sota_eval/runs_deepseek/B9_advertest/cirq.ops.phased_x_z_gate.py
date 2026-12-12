# === Segment 0 ===
import math
import numpy as np
import pytest
import sympy
import cirq

def test_phased_xz_gate_init_and_properties_s0_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert gate.x_exponent == 0.5
    assert gate.z_exponent == 0.25
    assert gate.axis_phase_exponent == 0.125

def test_phased_xz_gate_num_qubits_s0_2():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert cirq.num_qubits(gate) == 1

def test_phased_xz_gate_from_zyz_angles_s0_3():
    gate = cirq.PhasedXZGate.from_zyz_angles(0.1, 0.2, 0.3)
    assert isinstance(gate, cirq.PhasedXZGate)
    assert np.isclose(gate.x_exponent, 0.2 / np.pi)
    assert np.isclose(gate.z_exponent, (0.1 + 0.3) / np.pi)
    assert np.isclose(gate.axis_phase_exponent, -0.1 / np.pi + 0.5)

def test_phased_xz_gate_from_zyz_exponents_s0_4():
    gate = cirq.PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.2, z1=0.3)
    assert np.isclose(gate.x_exponent, 0.2)
    assert np.isclose(gate.z_exponent, 0.4)
    assert np.isclose(gate.axis_phase_exponent, 0.4)

def test_phased_xz_gate_canonical_negative_x_s0_5():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert np.isclose(canonical.x_exponent, 0.5)
    assert np.isclose(canonical.axis_phase_exponent, 1.0)

def test_phased_xz_gate_canonical_x_zero_s0_6():
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0

def test_phased_xz_gate_canonical_x_greater_than_one_s0_7():
    gate = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert np.isclose(canonical.x_exponent, 0.5)
    assert np.isclose(canonical.axis_phase_exponent, 1.0)

def test_phased_xz_gate_canonical_x_one_z_nonzero_s0_8():
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert np.isclose(canonical.x_exponent, 1.0)
    assert np.isclose(canonical.z_exponent, 0.0)
    assert np.isclose(canonical.axis_phase_exponent, 0.25)

def test_phased_xz_gate_canonical_z_wrap_s0_9():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=2.5, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert np.isclose(canonical.z_exponent, 0.5)

def test_phased_xz_gate_canonical_a_wrap_s0_10():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=2.5)
    canonical = gate._canonical()
    assert np.isclose(canonical.axis_phase_exponent, 0.5)

def test_phased_xz_gate_value_equality_s0_11():
    g1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    g2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    g3 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.126)
    assert g1 == g2
    assert g1 != g3

def test_phased_xz_gate_value_equality_periodic_s0_12():
    g1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    g2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=2.25, axis_phase_exponent=0.125)
    assert g1 == g2

def test_phased_xz_gate_value_equality_parameterized_s0_13():
    x = sympy.Symbol('x')
    g1 = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    g2 = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    g3 = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.126)
    assert g1 == g2
    assert g1 != g3

def test_phased_xz_gate_from_matrix_roundtrip_s0_14():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    mat = cirq.unitary(gate)
    recovered = cirq.PhasedXZGate.from_matrix(mat)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(recovered), mat)

def test_phased_xz_gate_with_z_exponent_s0_15():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    new_gate = gate.with_z_exponent(0.75)
    assert new_gate.x_exponent == 0.5
    assert new_gate.z_exponent == 0.75
    assert new_gate.axis_phase_exponent == 0.125

def test_phased_xz_gate_qasm_s0_16():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(cirq.Circuit(gate(q)))
    assert 'u3' in qasm or 'U' in qasm

def test_phased_xz_gate_has_unitary_s0_17():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert cirq.has_unitary(gate)

def test_phased_xz_gate_has_unitary_parameterized_s0_18():
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert not cirq.has_unitary(gate)

def test_phased_xz_gate_unitary_parameterized_returns_none_s0_19():
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert gate._unitary_() is None

def test_phased_xz_gate_unitary_half_x_s0_20():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(gate)
    expected = cirq.unitary(cirq.X ** 0.5)
    assert cirq.allclose_up_to_global_phase(u, expected)

def test_phased_xz_gate_unitary_quarter_x_s0_21():
    gate = cirq.PhasedXZGate(x_exponent=0.25, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(gate)
    expected = cirq.unitary(cirq.X ** 0.25)
    assert cirq.allclose_up_to_global_phase(u, expected)

def test_phased_xz_gate_decompose_s0_22():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate._decompose_([q]))
    assert len(circuit) == 3
    assert cirq.allclose_up_to_global_phase(cirq.unitary(circuit), cirq.unitary(gate))

def test_phased_xz_gate_pow_one_s0_23():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert gate ** 1 is gate

def test_phased_xz_gate_pow_neg_one_s0_24():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    inv = gate ** (-1)
    assert isinstance(inv, cirq.PhasedXZGate)
    assert np.isclose(inv.x_exponent, -0.5)
    assert np.isclose(inv.z_exponent, -0.25)
    assert np.isclose(inv.axis_phase_exponent, 0.25 + 0.125)

def test_phased_xz_gate_pow_other_returns_notimplemented_s0_25():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert gate.__pow__(2) is NotImplemented

def test_phased_xz_gate_is_parameterized_false_s0_26():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert not cirq.is_parameterized(gate)

def test_phased_xz_gate_is_parameterized_true_s0_27():
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert cirq.is_parameterized(gate)

def test_phased_xz_gate_parameter_names_s0_28():
    x = sympy.Symbol('x')
    y = sympy.Symbol('y')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=y, axis_phase_exponent=0.125)
    assert cirq.parameter_names(gate) == {'x', 'y'}

def test_phased_xz_gate_resolve_parameters_s0_29():
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    resolved = cirq.resolve_parameters(gate, {'x': 0.5})
    assert resolved.x_exponent == 0.5
    assert resolved.z_exponent == 0.25
    assert resolved.axis_phase_exponent == 0.125

def test_phased_xz_gate_resolve_parameters_complex_raises_s0_30():
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'x': 1 + 2j})

def test_phased_xz_gate_resolve_parameters_z_complex_raises_s0_31():
    z = sympy.Symbol('z')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=z, axis_phase_exponent=0.125)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'z': 1 + 2j})

def test_phased_xz_gate_resolve_parameters_a_complex_raises_s0_32():
    a = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, {'a': 1 + 2j})

def test_phased_xz_gate_resolve_parameters_real_int_s0_33():
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    resolved = cirq.resolve_parameters(gate, {'x': 1})
    assert resolved.x_exponent == 1.0
    assert isinstance(resolved.x_exponent, float)

def test_phased_xz_gate_phase_by_s0_34():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    phased = cirq.phase_by(gate, 0.25, 0)
    assert np.isclose(phased.x_exponent, 0.5)
    assert np.isclose(phased.z_exponent, 0.25)
    assert np.isclose(phased.axis_phase_exponent, 0.125 + 0.5)

def test_phased_xz_gate_pauli_expansion_s0_35():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}

def test_phased_xz_gate_pauli_expansion_parameterized_s0_36():
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert gate._pauli_expansion_() is NotImplemented

def test_phased_xz_gate_circuit_diagram_info_s0_37():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    info = cirq.circuit_diagram_info(gate)
    assert 'PhXZ' in info.wire_symbols[0]

def test_phased_xz_gate_str_s0_38():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    s = str(gate)
    assert 'PhXZ' in s

def test_phased_xz_gate_repr_s0_39():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    r = repr(gate)
    assert 'cirq.PhasedXZGate' in r
    assert 'x_exponent=0.5' in r
    assert 'z_exponent=0.25' in r
    assert 'axis_phase_exponent=0.125' in r

def test_phased_xz_gate_repr_eval_s0_40():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert eval(repr(gate), {'cirq': cirq}) == gate

def test_phased_xz_gate_json_dict_s0_41():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    d = gate._json_dict_()
    assert d['x_exponent'] == 0.5
    assert d['z_exponent'] == 0.25
    assert d['axis_phase_exponent'] == 0.125

def test_phased_xz_gate_json_roundtrip_s0_42():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert cirq.read_json(json_text=cirq.to_json(gate)) == gate

def test_phased_xz_gate_has_stabilizer_effect_true_s0_43():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.has_stabilizer_effect(gate)

def test_phased_xz_gate_has_stabilizer_effect_false_s0_44():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not cirq.has_stabilizer_effect(gate)

def test_phased_xz_gate_has_stabilizer_effect_parameterized_s0_45():
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not cirq.has_stabilizer_effect(gate)

def test_phased_xz_gate_canonical_clifford_none_s0_46():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate.canonical_clifford() is None

def test_phased_xz_gate_canonical_clifford_self_s0_47():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate.canonical_clifford() is gate

def test_phased_xz_gate_canonical_clifford_rounded_s0_48():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate.canonical_clifford()
    assert canonical is not None
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0

def test_canonical_xza_mod_2_negative_x_s0_49():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert np.isclose(x, 0.5)
    assert np.isclose(a, 1.0)

def test_canonical_xza_mod_2_x_zero_s0_50():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(0.0, 0.5, 0.3)
    assert x == 0.0
    assert a == 0.0

def test_canonical_xza_mod_2_x_greater_than_one_s0_51():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert np.isclose(x, 0.5)
    assert np.isclose(a, 1.0)

def test_canonical_xza_mod_2_x_one_z_nonzero_s0_52():
    x, z, a = cirq.ops.phased_x_z_gate._canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert np.isclose(x, 1.0)
    assert np.isclose(z, 0.0)
    assert np.isclose(a, 0.25)

def test_clifford_as_phasedzx_params_contains_identity_s0_53():
    params = cirq.ops.phased_x_z_gate._clifford_as_phasedzx_params()
    assert (0.0, 0.0, 0.0) in params

def test_clifford_as_phasedzx_params_is_frozenset_s0_54():
    params = cirq.ops.phased_x_z_gate._clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)

def test_phased_xz_gate_unitary_matches_decomposition_s0_55():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate._decompose_([q]))
    assert cirq.allclose_up_to_global_phase(cirq.unitary(circuit), cirq.unitary(gate))

def test_phased_xz_gate_pow_neg_one_unitary_s0_56():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    inv = gate ** (-1)
    product = cirq.unitary(gate) @ cirq.unitary(inv)
    assert cirq.allclose_up_to_global_phase(product, np.eye(2))

def test_phased_xz_gate_phase_by_unitary_s0_57():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    phased = cirq.phase_by(gate, 0.25, 0)
    expected = cirq.unitary(cirq.Z ** 0.5) @ cirq.unitary(gate) @ cirq.unitary(cirq.Z ** (-0.5))
    assert cirq.allclose_up_to_global_phase(cirq.unitary(phased), expected)

def test_phased_xz_gate_from_matrix_identity_s0_58():
    mat = np.eye(2, dtype=np.complex128)
    gate = cirq.PhasedXZGate.from_matrix(mat)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(gate), mat)

def test_phased_xz_gate_from_matrix_x_s0_59():
    mat = cirq.unitary(cirq.X)
    gate = cirq.PhasedXZGate.from_matrix(mat)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(gate), mat)

def test_phased_xz_gate_from_matrix_z_s0_60():
    mat = cirq.unitary(cirq.Z)
    gate = cirq.PhasedXZGate.from_matrix(mat)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(gate), mat)

def test_phased_xz_gate_from_matrix_h_s0_61():
    mat = cirq.unitary(cirq.H)
    gate = cirq.PhasedXZGate.from_matrix(mat)
    assert cirq.allclose_up_to_global_phase(cirq.unitary(gate), mat)

def test_phased_xz_gate_equality_with_different_types_s0_62():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert gate != cirq.X

def test_phased_xz_gate_hash_s0_63():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    gate2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert hash(gate1) == hash(gate2)

def test_phased_xz_gate_parameterized_hash_s0_64():
    x = sympy.Symbol('x')
    gate1 = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    gate2 = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.125)
    assert hash(gate1) == hash(gate2)

def test_phased_xz_gate_unitary_x_zero_s0_65():
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    u = cirq.unitary(gate)
    expected = cirq.unitary(cirq.Z ** 0.5)
    assert cirq.allclose_up_to_global_phase(u, expected)

def test_phased_xz_gate_unitary_x_one_s0_66():
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(gate)
    expected = cirq.unitary(cirq.X)
    assert cirq.allclose_up_to_global_phase(u, expected)

# === Segment 1 ===
import numpy as np
import cirq

def test_canonical_x_zero_axis_phase_irrelevant_s1_1():
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.25)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0
    assert canonical.z_exponent == 0.5

# === Segment 2 ===
import cirq

def test_canonical_x_exponent_negative_large_s2_1():
    gate = cirq.PhasedXZGate(x_exponent=-3.0, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 1.0
    assert canonical.axis_phase_exponent == 1.0
    assert canonical.z_exponent == 0.0

# === Segment 3 ===
import cirq

def test_canonical_z_exponent_mod_2_s3_1():
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=3.5, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.z_exponent == -0.5
    assert canonical.x_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0

# === Segment 4 ===
import cirq

def test_canonical_z_exponent_exactly_one_s4_1():
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.z_exponent == 1.0
    assert canonical.x_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0

# === Segment 5 ===
import cirq

def test_canonical_z_exponent_negative_after_mod_s5_1():
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=7.5, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.z_exponent == -0.5
    assert canonical.x_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0

# === Segment 6 ===
import cirq

def test_canonical_axis_phase_exponent_negative_after_mod_s6_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.5)
    canonical = gate._canonical()
    assert canonical.axis_phase_exponent == -0.5
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0

# === Segment 7 ===
import cirq

def test_canonical_x_exponent_zero_axis_phase_irrelevant_s7_1():
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.25)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0
    assert canonical.z_exponent == 0.5

# === Segment 8 ===
import cirq

def test_canonical_negative_x_exponent_axis_phase_shift_s8_1():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.axis_phase_exponent == 1.0
    assert canonical.z_exponent == 0.0

# === Segment 9 ===
import cirq

def test_phased_xz_gate_equality_distinguishes_different_gates_s9_1():
    gate_a = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.0)
    gate_b = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.75, axis_phase_exponent=0.0)
    assert gate_a != gate_b
    gate_c = cirq.PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.0)
    gate_d = cirq.PhasedXZGate(x_exponent=0.75, z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate_c != gate_d
    gate_e = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.0)
    assert gate_a == gate_e

# === Segment 10 ===
import cirq

def test_phased_xz_gate_equality_distinguishes_axis_phase_exponent_s10_1():
    gate_a = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.0)
    gate_b = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.5)
    assert gate_a != gate_b
    gate_c = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.0)
    assert gate_a == gate_c

# === Segment 11 ===
import cirq

def test_phased_xz_gate_equality_distinguishes_different_z_exponent_s11_1():
    gate_a = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.0)
    gate_b = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.75, axis_phase_exponent=0.0)
    assert gate_a != gate_b
    gate_c = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.0)
    assert gate_a == gate_c

# === Segment 12 ===
import cirq

def test_phased_xz_gate_canonical_axis_phase_exponent_sign_s12_1():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 1.0

# === Segment 13 ===
import cirq

def test_phased_xz_gate_canonical_swaps_x_and_z_exponents_s13_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.25
    assert canonical.axis_phase_exponent == 0.0

# === Segment 14 ===
import cirq

def test_phased_xz_gate_canonical_axis_phase_exponent_value_s14_1():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 1.0

# === Segment 15 ===
import cirq

def test_phased_xz_gate_canonical_axis_phase_exponent_doubled_s15_1():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 1.0

# === Segment 16 ===
import cirq

def test_phased_xz_gate_canonical_axis_phase_exponent_minus_one_s16_1():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 1.0

# === Segment 17 ===
import cirq

def test_phased_xz_gate_canonical_axis_phase_exponent_halved_s17_1():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 1.0

# === Segment 18 ===
import cirq

def test_phased_xz_gate_canonical_negative_x_axis_phase_exponent_s18_1():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.25)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    gate_a = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    gate_b = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.0)
    assert gate_a == gate_b
    assert gate_a._canonical().axis_phase_exponent == 1.0
    assert gate_b._canonical().axis_phase_exponent == 1.0

# === Segment 19 ===
import cirq

def test_phased_xz_gate_approx_eq_same_x_exponent_s19_1():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    gate2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    assert cirq.approx_eq(gate1, gate2)

# === Segment 20 ===
import cirq
import numpy as np

def test_phased_xz_gate_from_matrix_returns_gate_s20_1():
    mat = cirq.unitary(cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1))
    gate = cirq.PhasedXZGate.from_matrix(mat)
    assert isinstance(gate, cirq.PhasedXZGate)
    np.testing.assert_allclose(cirq.unitary(gate), mat, atol=1e-08)

# === Segment 21 ===
import cirq
import numpy as np

def test_phased_xz_gate_from_matrix_returns_gate_with_correct_unitary_s21_1():
    mat = cirq.unitary(cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1))
    gate = cirq.PhasedXZGate.from_matrix(mat)
    assert isinstance(gate, cirq.PhasedXZGate)
    np.testing.assert_allclose(cirq.unitary(gate), mat, atol=1e-08)

# === Segment 22 ===
import cirq
import numpy as np

def test_phased_xz_gate_from_matrix_returns_gate_not_comparison_s22_1():
    mat = cirq.unitary(cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1))
    gate = cirq.PhasedXZGate.from_matrix(mat)
    assert isinstance(gate, cirq.PhasedXZGate)
    np.testing.assert_allclose(cirq.unitary(gate), mat, atol=1e-08)

# === Segment 23 ===
import cirq

def test_phased_xz_gate_approx_eq_differs_in_z_s23_1():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    gate2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.75, axis_phase_exponent=0.1)
    assert not cirq.approx_eq(gate1, gate2)

# === Segment 24 ===
import cirq

def test_phased_xz_gate_approx_eq_differs_in_axis_phase_s24_1():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    gate2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.6)
    assert not cirq.approx_eq(gate1, gate2)

# === Segment 25 ===
import cirq

def test_phased_xz_gate_approx_eq_differs_in_x_only_s25_1():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    gate2 = cirq.PhasedXZGate(x_exponent=0.75, z_exponent=0.25, axis_phase_exponent=0.1)
    assert not cirq.approx_eq(gate1, gate2)

# === Segment 26 ===
import cirq

def test_phased_xz_gate_approx_eq_differs_in_z_only_s26_1():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    gate2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.75, axis_phase_exponent=0.1)
    assert not cirq.approx_eq(gate1, gate2)

# === Segment 27 ===
import cirq

def test_phased_xz_gate_approx_eq_same_z_different_x_and_axis_phase_s27_1():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    gate2 = cirq.PhasedXZGate(x_exponent=0.75, z_exponent=0.25, axis_phase_exponent=0.6)
    assert not cirq.approx_eq(gate1, gate2)

# === Segment 28 ===
import cirq

def test_phased_xz_gate_approx_eq_axis_phase_only_difference_s28_1():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    gate2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.6)
    assert not cirq.approx_eq(gate1, gate2)

# === Segment 29 ===
import cirq

def test_phased_xz_gate_approx_eq_returns_false_for_equal_gates_s29_1():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    gate2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    assert cirq.approx_eq(gate1, gate2)

# === Segment 30 ===
import cirq

def test_phased_xz_gate_approx_eq_differs_in_x_and_z_but_same_axis_phase_s30_1():
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    gate2 = cirq.PhasedXZGate(x_exponent=0.75, z_exponent=0.75, axis_phase_exponent=0.1)
    assert not cirq.approx_eq(gate1, gate2)

# === Segment 31 ===
import cirq

def test_phased_xz_gate_canonical_preserves_axis_phase_exponent_s31_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert cirq.approx_eq(gate, canonical)
    assert abs(canonical.axis_phase_exponent - 0.3) < 1e-08

# === Segment 32 ===
import cirq

def test_phased_xz_gate_canonical_swaps_x_and_z_exponents_s32_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert abs(canonical.x_exponent - 0.5) < 1e-08
    assert abs(canonical.z_exponent - 0.25) < 1e-08
    assert cirq.approx_eq(gate, canonical)

# === Segment 33 ===
import cirq

def test_phased_xz_gate_canonical_preserves_axis_phase_exponent_value_s33_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert abs(canonical.axis_phase_exponent - 0.3) < 1e-08
    assert cirq.approx_eq(gate, canonical)

# === Segment 34 ===
import cirq

def test_phased_xz_gate_canonical_does_not_double_axis_phase_exponent_s34_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert abs(canonical.axis_phase_exponent - 0.3) < 1e-08
    assert cirq.approx_eq(gate, canonical)

# === Segment 35 ===
import cirq

def test_phased_xz_gate_canonical_axis_phase_exponent_not_shifted_by_one_s35_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert abs(canonical.axis_phase_exponent - 0.3) < 1e-08
    assert cirq.approx_eq(gate, canonical)

# === Segment 36 ===
import cirq

def test_phased_xz_gate_canonical_axis_phase_exponent_not_halved_s36_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert abs(canonical.axis_phase_exponent - 0.3) < 1e-08
    assert cirq.approx_eq(gate, canonical)

# === Segment 37 ===
import cirq

def test_phased_xz_gate_canonical_returns_gate_not_bool_s37_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert isinstance(canonical, cirq.PhasedXZGate)
    assert abs(canonical.x_exponent - 0.5) < 1e-08
    assert abs(canonical.z_exponent - 0.25) < 1e-08
    assert abs(canonical.axis_phase_exponent - 0.3) < 1e-08
    assert cirq.approx_eq(gate, canonical)

# === Segment 38 ===
import cirq

def test_phased_xz_gate_canonical_returns_gate_with_correct_exponents_s38_1():
    gate = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert isinstance(canonical, cirq.PhasedXZGate)
    assert abs(canonical.x_exponent - 0.5) < 1e-08
    assert abs(canonical.z_exponent - 0.25) < 1e-08
    assert abs(canonical.axis_phase_exponent - -0.7) < 1e-08
    assert cirq.approx_eq(gate, canonical)

# === Segment 39 ===
import cirq

def test_phased_xz_gate_canonical_returns_gate_instance_s39_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert isinstance(canonical, cirq.PhasedXZGate)
    assert abs(canonical.x_exponent - 0.5) < 1e-08
    assert abs(canonical.z_exponent - 0.25) < 1e-08
    assert abs(canonical.axis_phase_exponent - 0.3) < 1e-08
    assert cirq.approx_eq(gate, canonical)

# === Segment 40 ===
import cirq

def test_phased_xz_gate_canonical_axis_phase_exponent_not_shifted_by_two_s40_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert abs(canonical.axis_phase_exponent - 0.3) < 1e-08
    assert abs(canonical.axis_phase_exponent - 2.3) > 1e-08

# === Segment 41 ===
import cirq

def test_phased_xz_gate_canonical_axis_phase_exponent_not_shifted_by_minus_two_s41_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.3)
    canonical = gate._canonical()
    assert abs(canonical.axis_phase_exponent - 0.3) < 1e-08
    assert abs(canonical.axis_phase_exponent - -1.7) > 1e-08
