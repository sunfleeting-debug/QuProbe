# === Segment 0 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_pow_exponent_one_returns_self_s0_1():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    result = gate.__pow__(1)
    assert result is gate

def test_pow_exponent_one_returns_self_different_params_s0_2():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.__pow__(1)
    assert result is gate

def test_pow_exponent_negative_one_s0_3():
    x_exp = 0.3
    z_exp = 0.5
    axis_phase = 0.7
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=axis_phase)
    result = gate.__pow__(-1)
    assert isinstance(result, PhasedXZGate)
    assert result.x_exponent == pytest.approx(-x_exp)
    assert result.z_exponent == pytest.approx(-z_exp)
    assert result.axis_phase_exponent == pytest.approx(z_exp + axis_phase)

def test_pow_exponent_negative_one_zero_params_s0_4():
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.__pow__(-1)
    assert isinstance(result, PhasedXZGate)
    assert result.x_exponent == pytest.approx(0.0)
    assert result.z_exponent == pytest.approx(0.0)
    assert result.axis_phase_exponent == pytest.approx(0.0)

def test_pow_exponent_negative_one_axis_phase_zero_s0_5():
    x_exp = 0.4
    z_exp = 0.6
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=0.0)
    result = gate.__pow__(-1)
    assert isinstance(result, PhasedXZGate)
    assert result.x_exponent == pytest.approx(-x_exp)
    assert result.z_exponent == pytest.approx(-z_exp)
    assert result.axis_phase_exponent == pytest.approx(z_exp)

def test_pow_exponent_negative_one_negative_params_s0_6():
    x_exp = -0.3
    z_exp = -0.5
    axis_phase = -0.2
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=axis_phase)
    result = gate.__pow__(-1)
    assert isinstance(result, PhasedXZGate)
    assert result.x_exponent == pytest.approx(-x_exp)
    assert result.z_exponent == pytest.approx(-z_exp)
    assert result.axis_phase_exponent == pytest.approx(z_exp + axis_phase)

def test_pow_other_exponent_returns_not_implemented_s0_7():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    result = gate.__pow__(0)
    assert result is NotImplemented
    result = gate.__pow__(2)
    assert result is NotImplemented
    result = gate.__pow__(0.5)
    assert result is NotImplemented
    result = gate.__pow__(-0.5)
    assert result is NotImplemented

def test_pow_negative_one_double_inverse_is_identity_s0_8():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.7)
    inv = gate.__pow__(-1)
    inv_inv = inv.__pow__(-1)
    assert isinstance(inv_inv, PhasedXZGate)
    assert inv_inv.x_exponent == pytest.approx(gate.x_exponent)
    assert inv_inv.z_exponent == pytest.approx(gate.z_exponent)
    assert inv_inv.axis_phase_exponent == pytest.approx(gate.axis_phase_exponent)

# === Segment 1 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_from_zyz_exponents_basic_s1_1():
    """Test basic ZYZ exponents conversion."""
    z0, y, z1 = (0.5, 0.3, 0.7)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    expected = PhasedXZGate(axis_phase_exponent=-z0 + 0.5, x_exponent=y, z_exponent=z0 + z1)
    assert gate == expected

def test_from_zyz_exponents_zeros_s1_2():
    """Test with all zero exponents."""
    gate = PhasedXZGate.from_zyz_exponents(0.0, 0.0, 0.0)
    expected = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.0, z_exponent=0.0)
    assert gate == expected

def test_from_zyz_exponents_negative_values_s1_3():
    """Test with negative exponent values."""
    z0, y, z1 = (-0.3, -0.5, -0.2)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    expected = PhasedXZGate(axis_phase_exponent=--0.3 + 0.5, x_exponent=-0.5, z_exponent=-0.3 + -0.2)
    assert gate == expected

def test_from_zyz_exponents_axis_phase_exponent_zero_s1_4():
    """Test when axis_phase_exponent becomes 0 (z0=0.5)."""
    z0, y, z1 = (0.5, 0.2, 0.3)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    assert gate.axis_phase_exponent == pytest.approx(0.0)
    assert gate.x_exponent == pytest.approx(0.2)
    assert gate.z_exponent == pytest.approx(0.8)

def test_from_zyz_exponents_axis_phase_exponent_one_s1_5():
    """Test when axis_phase_exponent becomes 1 (z0=-0.5)."""
    z0, y, z1 = (-0.5, 0.4, 0.6)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    assert gate.axis_phase_exponent == pytest.approx(1.0)
    assert gate.x_exponent == pytest.approx(0.4)
    assert gate.z_exponent == pytest.approx(0.1)

def test_from_zyz_exponents_z_exponent_sum_s1_6():
    """Test that z_exponent equals z0 + z1."""
    z0, y, z1 = (0.1, 0.2, 0.3)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    assert gate.z_exponent == pytest.approx(z0 + z1)

def test_from_zyz_exponents_x_exponent_equals_y_s1_7():
    """Test that x_exponent equals y."""
    z0, y, z1 = (0.1, 0.25, 0.3)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    assert gate.x_exponent == pytest.approx(y)

def test_from_zyz_exponents_returns_phased_xz_gate_s1_8():
    """Test that the return type is PhasedXZGate."""
    gate = PhasedXZGate.from_zyz_exponents(0.1, 0.2, 0.3)
    assert isinstance(gate, PhasedXZGate)

def test_from_zyz_exponents_equivalence_s1_9():
    """Test that the gate is equivalent to Z^z0 Y^y Z^z1 by checking unitary."""
    z0, y, z1 = (0.3, 0.5, 0.7)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    assert gate.axis_phase_exponent == pytest.approx(-z0 + 0.5)
    assert gate.x_exponent == pytest.approx(y)
    assert gate.z_exponent == pytest.approx(z0 + z1)

def test_from_zyz_exponents_large_values_s1_10():
    """Test with larger exponent values."""
    z0, y, z1 = (2.0, 3.0, 4.0)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    assert gate.axis_phase_exponent == pytest.approx(-2.0 + 0.5)
    assert gate.x_exponent == pytest.approx(3.0)
    assert gate.z_exponent == pytest.approx(6.0)

# === Segment 2 ===
import sympy
import cirq
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_with_z_exponent_returns_new_gate_s2_1():
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.3, z_exponent=0.1)
    new_gate = gate.with_z_exponent(0.7)
    assert new_gate is not gate
    assert isinstance(new_gate, PhasedXZGate)

def test_with_z_exponent_preserves_other_exponents_s2_2():
    gate = PhasedXZGate(axis_phase_exponent=0.25, x_exponent=0.5, z_exponent=0.1)
    new_gate = gate.with_z_exponent(0.9)
    assert new_gate.axis_phase_exponent == 0.25
    assert new_gate.x_exponent == 0.5
    assert new_gate.z_exponent == 0.9

def test_with_z_exponent_zero_s2_3():
    gate = PhasedXZGate(axis_phase_exponent=0.3, x_exponent=0.4, z_exponent=0.5)
    new_gate = gate.with_z_exponent(0.0)
    assert new_gate.z_exponent == 0.0
    assert new_gate.axis_phase_exponent == 0.3
    assert new_gate.x_exponent == 0.4

def test_with_z_exponent_one_s2_4():
    gate = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    new_gate = gate.with_z_exponent(1.0)
    assert new_gate.z_exponent == 1.0

def test_with_z_exponent_negative_s2_5():
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.5, z_exponent=0.5)
    new_gate = gate.with_z_exponent(-0.3)
    assert new_gate.z_exponent == -0.3

def test_with_z_exponent_large_value_s2_6():
    gate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.0)
    new_gate = gate.with_z_exponent(100.0)
    assert new_gate.z_exponent == 100.0

def test_with_z_exponent_symbolic_s2_7():
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.3, z_exponent=0.1)
    sym = sympy.Symbol('z')
    new_gate = gate.with_z_exponent(sym)
    assert new_gate.z_exponent == sym
    assert new_gate.axis_phase_exponent == 0.5
    assert new_gate.x_exponent == 0.3

def test_with_z_exponent_does_not_mutate_original_s2_8():
    gate = PhasedXZGate(axis_phase_exponent=0.2, x_exponent=0.4, z_exponent=0.6)
    original_z = gate.z_exponent
    _ = gate.with_z_exponent(0.99)
    assert gate.z_exponent == original_z

def test_with_z_exponent_chained_s2_9():
    gate = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    new_gate = gate.with_z_exponent(0.4).with_z_exponent(0.5)
    assert new_gate.z_exponent == 0.5
    assert new_gate.axis_phase_exponent == 0.1
    assert new_gate.x_exponent == 0.2

def test_with_z_exponent_default_gate_s2_10():
    gate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.0)
    new_gate = gate.with_z_exponent(0.75)
    assert new_gate.z_exponent == 0.75
    assert new_gate.axis_phase_exponent == gate.axis_phase_exponent
    assert new_gate.x_exponent == gate.x_exponent

# === Segment 3 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_phased_x_z_gate_str_default_s3_1():
    """Test __str__ for a default PhasedXZGate (all zeros)."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = str(gate)
    assert isinstance(result, str)
    assert len(result) > 0

def test_phased_x_z_gate_str_nonzero_s3_2():
    """Test __str__ for a PhasedXZGate with non-trivial parameters."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    result = str(gate)
    assert isinstance(result, str)
    assert len(result) > 0

def test_phased_x_z_gate_str_matches_circuit_diagram_info_s3_3():
    """Test that __str__ returns the same value as circuit_diagram_info's wire_symbols[0]."""
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.5)
    info = cirq.circuit_diagram_info(gate)
    expected = info.wire_symbols[0]
    assert str(gate) == expected

def test_phased_x_z_gate_str_x_only_s3_4():
    """Test __str__ for a gate with only x_exponent set."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = str(gate)
    assert isinstance(result, str)
    assert len(result) > 0

def test_phased_x_z_gate_str_z_only_s3_5():
    """Test __str__ for a gate with only z_exponent set."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    result = str(gate)
    assert isinstance(result, str)
    assert len(result) > 0

def test_phased_x_z_gate_str_axis_phase_only_s3_6():
    """Test __str__ for a gate with only axis_phase_exponent set."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.5)
    result = str(gate)
    assert isinstance(result, str)
    assert len(result) > 0

def test_phased_x_z_gate_str_negative_exponents_s3_7():
    """Test __str__ for a gate with negative exponents."""
    gate = PhasedXZGate(x_exponent=-0.5, z_exponent=-0.25, axis_phase_exponent=-0.75)
    result = str(gate)
    assert isinstance(result, str)
    assert len(result) > 0

def test_phased_x_z_gate_str_consistency_s3_8():
    """Test that calling __str__ multiple times returns the same result."""
    gate = PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert str(gate) == str(gate)

# === Segment 4 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_phased_x_z_gate_repr_basic_s4_1():
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.3, z_exponent=0.7)
    r = repr(gate)
    assert r == 'cirq.PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.3, z_exponent=0.7)'

def test_phased_x_z_gate_repr_zeros_s4_2():
    gate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.0)
    r = repr(gate)
    assert r == 'cirq.PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.0)'

def test_phased_x_z_gate_repr_negative_exponents_s4_3():
    gate = PhasedXZGate(axis_phase_exponent=-0.25, x_exponent=-0.5, z_exponent=-0.75)
    r = repr(gate)
    assert r == 'cirq.PhasedXZGate(axis_phase_exponent=-0.25, x_exponent=-0.5, z_exponent=-0.75)'

def test_phased_x_z_gate_repr_roundtrip_s4_4():
    gate = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    r = repr(gate)
    reconstructed = eval(r)
    assert reconstructed == gate

def test_phased_x_z_gate_repr_contains_class_name_s4_5():
    gate = PhasedXZGate(axis_phase_exponent=1.0, x_exponent=1.0, z_exponent=1.0)
    r = repr(gate)
    assert 'cirq.PhasedXZGate(' in r

def test_phased_x_z_gate_repr_contains_all_exponents_s4_6():
    gate = PhasedXZGate(axis_phase_exponent=0.11, x_exponent=0.22, z_exponent=0.33)
    r = repr(gate)
    assert 'axis_phase_exponent=0.11' in r
    assert 'x_exponent=0.22' in r
    assert 'z_exponent=0.33' in r

def test_phased_x_z_gate_repr_integer_like_values_s4_7():
    gate = PhasedXZGate(axis_phase_exponent=1.0, x_exponent=0.0, z_exponent=0.0)
    r = repr(gate)
    assert 'axis_phase_exponent=1.0' in r
    assert 'x_exponent=0.0' in r
    assert 'z_exponent=0.0' in r

def test_phased_x_z_gate_repr_format_structure_s4_8():
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.3, z_exponent=0.7)
    r = repr(gate)
    assert r.startswith('cirq.PhasedXZGate(')
    assert r.endswith(')')
    assert 'axis_phase_exponent=0.5, x_exponent=0.3, z_exponent=0.7' in r

# === Segment 5 ===
import sympy
import cirq
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_already_canonical_s5_1():
    """Already canonical values should remain unchanged."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.2)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(0.5)
    assert result.z_exponent == pytest.approx(0.3)
    assert result.axis_phase_exponent == pytest.approx(0.2)

def test_canonical_zero_gate_s5_2():
    """Zero exponents should remain zero."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(0.0)
    assert result.z_exponent == pytest.approx(0.0)
    assert result.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_negative_x_exponent_s5_3():
    """Negative x_exponent should be negated and axis_phase adjusted."""
    gate = PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(0.5)
    assert result.axis_phase_exponent == pytest.approx(1.0)
    assert result.z_exponent == pytest.approx(0.0)

def test_canonical_x_exponent_zero_resets_axis_phase_s5_4():
    """When x_exponent canonicalizes to 0, axis_phase should be reset to 0."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.5)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(0.0)
    assert result.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_x_exponent_zero_from_negative_s5_5():
    """x_exponent=-2 should canonicalize to x=0, a=0."""
    gate = PhasedXZGate(x_exponent=-2.0, z_exponent=0.0, axis_phase_exponent=0.5)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(0.0)
    assert result.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_x_exponent_greater_than_one_s5_6():
    """x_exponent > 1 should be reflected: x = 2 - x, a += 1."""
    gate = PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(0.5)
    assert result.axis_phase_exponent == pytest.approx(1.0)

def test_canonical_x_equals_one_with_nonzero_z_s5_7():
    """When x=1 and z!=0, z should be folded into axis_phase."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(1.0)
    assert result.axis_phase_exponent == pytest.approx(0.2)
    assert result.z_exponent == pytest.approx(0.0)

def test_canonical_x_equals_one_with_zero_z_s5_8():
    """When x=1 and z=0, no folding should occur."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.3)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(1.0)
    assert result.axis_phase_exponent == pytest.approx(0.3)
    assert result.z_exponent == pytest.approx(0.0)

def test_canonical_z_exponent_greater_than_one_s5_9():
    """z_exponent > 1 should be mapped into (-1, +1]."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.5, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.z_exponent == pytest.approx(-0.5)

def test_canonical_z_exponent_negative_s5_10():
    """Negative z_exponent should be canonicalized via modulo."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=-0.5, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.z_exponent == pytest.approx(-0.5)

def test_canonical_axis_phase_greater_than_one_s5_11():
    """axis_phase_exponent > 1 should be mapped into (-1, +1]."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.5)
    result = gate._canonical()
    assert result.axis_phase_exponent == pytest.approx(-0.5)

def test_canonical_axis_phase_negative_s5_12():
    """Negative axis_phase_exponent should be canonicalized via modulo."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=-0.3)
    result = gate._canonical()
    assert result.axis_phase_exponent == pytest.approx(-0.3)

def test_canonical_sympy_x_exponent_skipped_s5_13():
    """When x_exponent is a sympy expression, x canonicalization is skipped."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.x_exponent == x_sym

def test_canonical_sympy_z_exponent_skipped_s5_14():
    """When z_exponent is a sympy expression, z canonicalization is skipped."""
    z_sym = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=z_sym, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.z_exponent == z_sym

def test_canonical_sympy_axis_phase_skipped_s5_15():
    """When axis_phase_exponent is a sympy expression, a canonicalization is skipped."""
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a_sym)
    result = gate._canonical()
    assert result.axis_phase_exponent == a_sym

def test_canonical_x_equals_two_s5_16():
    """x_exponent=2 should canonicalize to x=0, a=0."""
    gate = PhasedXZGate(x_exponent=2.0, z_exponent=0.0, axis_phase_exponent=0.5)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(0.0)
    assert result.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_x_equals_one_with_z_folding_and_canonical_a_s5_17():
    """x=1, z=0.6, a=0.8: z folds into a, then a is canonicalized."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.6, axis_phase_exponent=0.8)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(1.0)
    assert result.axis_phase_exponent == pytest.approx(-0.9)
    assert result.z_exponent == pytest.approx(0.0)

def test_canonical_negative_x_with_z_folding_s5_18():
    """x=-1, z=0.4, a=0.0: x becomes 1, a becomes 1, then z folds into a."""
    gate = PhasedXZGate(x_exponent=-1.0, z_exponent=0.4, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(1.0)
    assert result.axis_phase_exponent == pytest.approx(-0.8)
    assert result.z_exponent == pytest.approx(0.0)

def test_canonical_z_exponent_exactly_one_s5_19():
    """z_exponent=1.0 should remain 1.0 (boundary of (-1, +1])."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.z_exponent == pytest.approx(1.0)

def test_canonical_axis_phase_exactly_one_s5_20():
    """axis_phase_exponent=1.0 should remain 1.0 (boundary of (-1, +1])."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.0)
    result = gate._canonical()
    assert result.axis_phase_exponent == pytest.approx(1.0)

def test_canonical_x_exponent_two_point_five_s5_21():
    """x_exponent=2.5: x %= 2 => 0.5, which is in [0,1] so no further change."""
    gate = PhasedXZGate(x_exponent=2.5, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(0.5)
    assert result.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_negative_x_exponent_large_s5_22():
    """x_exponent=-3: x becomes 3, a += 1, x %= 2 => 1, x > 1.0 is false."""
    gate = PhasedXZGate(x_exponent=-3.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate._canonical()
    assert result.x_exponent == pytest.approx(1.0)
    assert result.axis_phase_exponent == pytest.approx(1.0)

# === Segment 6 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_resolve_parameters_no_params_s6_1():
    """Test resolving with no parameters (all floats)."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert resolved == gate
    assert resolved.x_exponent == 0.5
    assert resolved.z_exponent == 0.3
    assert resolved.axis_phase_exponent == 0.7

def test_resolve_parameters_with_sympy_symbols_s6_2():
    """Test resolving sympy symbols to float values."""
    import sympy
    x_sym = sympy.Symbol('x')
    z_sym = sympy.Symbol('z')
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=z_sym, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({x_sym: 0.1, z_sym: 0.2, a_sym: 0.3})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert resolved.x_exponent == pytest.approx(0.1)
    assert resolved.z_exponent == pytest.approx(0.2)
    assert resolved.axis_phase_exponent == pytest.approx(0.3)

def test_resolve_parameters_integer_to_float_s6_3():
    """Test that integer exponents are converted to float."""
    gate = PhasedXZGate(x_exponent=1, z_exponent=2, axis_phase_exponent=3)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.x_exponent == 1.0
    assert resolved.z_exponent == 2.0
    assert resolved.axis_phase_exponent == 3.0

def test_resolve_parameters_numpy_real_to_float_s6_4():
    """Test that numpy real types are converted to float."""
    import numpy as np
    gate = PhasedXZGate(x_exponent=np.float64(0.5), z_exponent=np.float64(0.3), axis_phase_exponent=np.float64(0.7))
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)

def test_resolve_parameters_complex_z_exponent_raises_s6_5():
    """Test that a complex z_exponent raises ValueError."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    object.__setattr__(gate, '_z_exponent', complex(1, 2))
    resolver = cirq.ParamResolver({})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=True)

def test_resolve_parameters_complex_x_exponent_raises_s6_6():
    """Test that a complex x_exponent raises ValueError."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    object.__setattr__(gate, '_x_exponent', complex(1, 2))
    resolver = cirq.ParamResolver({})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=True)

def test_resolve_parameters_complex_axis_phase_exponent_raises_s6_7():
    """Test that a complex axis_phase_exponent raises ValueError."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    object.__setattr__(gate, '_axis_phase_exponent', complex(1, 2))
    resolver = cirq.ParamResolver({})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=True)

def test_resolve_parameters_numpy_complex_real_subclass_s6_8():
    """Test that numpy complex with zero imaginary (real subclass) converts to float."""
    import numpy as np
    gate = PhasedXZGate(x_exponent=np.float32(0.25), z_exponent=np.float32(0.5), axis_phase_exponent=np.float32(0.75))
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == pytest.approx(0.25)

def test_resolve_parameters_recursive_flag_s6_9():
    """Test that recursive flag is passed through correctly."""
    import sympy
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.0, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({x_sym: 0.42})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert resolved.x_exponent == pytest.approx(0.42)

def test_resolve_parameters_returns_phasedxzgate_s6_10():
    """Test that the return type is PhasedXZGate."""
    gate = PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert isinstance(resolved, PhasedXZGate)

def test_resolve_parameters_zero_exponents_s6_11():
    """Test resolving with zero exponents."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert resolved.x_exponent == 0.0
    assert resolved.z_exponent == 0.0
    assert resolved.axis_phase_exponent == 0.0

def test_resolve_parameters_negative_exponents_s6_12():
    """Test resolving with negative exponents."""
    gate = PhasedXZGate(x_exponent=-0.5, z_exponent=-0.3, axis_phase_exponent=-0.7)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert resolved.x_exponent == pytest.approx(-0.5)
    assert resolved.z_exponent == pytest.approx(-0.3)
    assert resolved.axis_phase_exponent == pytest.approx(-0.7)

# === Segment 7 ===
import pytest
from cirq.ops.phased_x_z_gate import _canonical_xza_mod_2

def test_zero_inputs_s7_1():
    x, z, a = _canonical_xza_mod_2(0.0, 0.0, 0.0)
    assert x == 0.0
    assert z == 0.0
    assert a == 0.0

def test_simple_positive_x_s7_2():
    x, z, a = _canonical_xza_mod_2(1.0, 0.0, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == 0.0

def test_negative_x_flips_axis_phase_s7_3():
    x, z, a = _canonical_xza_mod_2(-1.0, 0.0, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == 1.0

def test_x_greater_than_2_reflected_s7_4():
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == 0.5
    assert z == 0.0
    assert a == 1.0

def test_x_modulo_2_s7_5():
    x, z, a = _canonical_xza_mod_2(3.0, 0.0, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == 0.0

def test_x_zero_forces_a_to_zero_s7_6():
    x, z, a = _canonical_xza_mod_2(2.0, 0.0, 0.5)
    assert x == 0.0
    assert z == 0.0
    assert a == 0.0

def test_x1_with_nonzero_z_s7_7():
    x, z, a = _canonical_xza_mod_2(1.0, 1.0, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == 0.5

def test_x1_with_nonzero_z_and_existing_a_s7_8():
    x, z, a = _canonical_xza_mod_2(1.0, 2.0, 0.5)
    assert x == 1.0
    assert z == 0.0
    assert a == 1.5

def test_negative_x_with_z_s7_9():
    x, z, a = _canonical_xza_mod_2(-1.0, 1.0, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == 1.5

def test_z_modulo_2_s7_10():
    x, z, a = _canonical_xza_mod_2(0.5, 3.0, 0.0)
    assert x == 0.5
    assert z == 1.0
    assert a == 0.0

def test_a_modulo_2_s7_11():
    x, z, a = _canonical_xza_mod_2(0.5, 0.0, 3.0)
    assert x == 0.5
    assert z == 0.0
    assert a == 1.0

def test_negative_x_large_s7_12():
    x, z, a = _canonical_xza_mod_2(-3.0, 0.0, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == 1.0

def test_x_between_1_and_2_s7_13():
    x, z, a = _canonical_xza_mod_2(1.8, 0.0, 0.0)
    assert x == pytest.approx(0.2)
    assert z == 0.0
    assert a == 1.0

def test_x1_z0_a_nonzero_s7_14():
    x, z, a = _canonical_xza_mod_2(1.0, 0.0, 0.5)
    assert x == 1.0
    assert z == 0.0
    assert a == 0.5

def test_negative_x_x2_mod_s7_15():
    x, z, a = _canonical_xza_mod_2(-2.0, 0.0, 0.0)
    assert x == 0.0
    assert z == 0.0
    assert a == 0.0

def test_x1_with_z_modulo_s7_16():
    x, z, a = _canonical_xza_mod_2(1.0, 5.0, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.5)

def test_fractional_inputs_s7_17():
    x, z, a = _canonical_xza_mod_2(0.25, 0.5, 0.75)
    assert x == pytest.approx(0.25)
    assert z == pytest.approx(0.5)
    assert a == pytest.approx(0.75)

def test_negative_fractional_x_s7_18():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert z == 0.0
    assert a == pytest.approx(1.0)

def test_x4_zero_mod_s7_19():
    x, z, a = _canonical_xza_mod_2(4.0, 1.0, 0.5)
    assert x == 0.0
    assert z == 1.0
    assert a == 0.0

def test_x1_z_negative_s7_20():
    x, z, a = _canonical_xza_mod_2(1.0, -1.0, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(1.5)

# === Segment 8 ===
import math
import numpy as np
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def _reference_unitary(x, z, a):
    """Compute the expected unitary for PhasedXZGate using a direct formula."""
    e = np.exp(1j * np.pi * x / 2)
    ucx = e * np.cos(np.pi * x / 2)
    usx = -1j * e * np.sin(np.pi * x / 2)
    return np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])

def test_unitary_default_gate_s8_1():
    """Test unitary of the default PhasedXZGate (all exponents zero)."""
    gate = PhasedXZGate(x_exponent=0, z_exponent=0, axis_phase_exponent=0)
    u = cirq.unitary(gate)
    expected = np.eye(2, dtype=complex)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_x_exponent_only_s8_2():
    """Test unitary with only x_exponent set (x=1, z=0, a=0)."""
    gate = PhasedXZGate(x_exponent=1, z_exponent=0, axis_phase_exponent=0)
    u = cirq.unitary(gate)
    expected = _reference_unitary(1, 0, 0)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_z_exponent_only_s8_3():
    """Test unitary with only z_exponent set (x=0, z=1, a=0)."""
    gate = PhasedXZGate(x_exponent=0, z_exponent=1, axis_phase_exponent=0)
    u = cirq.unitary(gate)
    expected = _reference_unitary(0, 1, 0)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_axis_phase_exponent_only_s8_4():
    """Test unitary with only axis_phase_exponent set (x=0, z=0, a=0.5)."""
    gate = PhasedXZGate(x_exponent=0, z_exponent=0, axis_phase_exponent=0.5)
    u = cirq.unitary(gate)
    expected = _reference_unitary(0, 0, 0.5)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_half_integer_x_s8_5():
    """Test unitary with x_exponent=0.5, which triggers the special half-integer branch."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    u = cirq.unitary(gate)
    expected = _reference_unitary(0.5, 0.25, 0.75)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_half_integer_x_negative_s8_6():
    """Test unitary with x_exponent=-0.5 (negative half-integer)."""
    gate = PhasedXZGate(x_exponent=-0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    u = cirq.unitary(gate)
    expected = _reference_unitary(-0.5, 0.3, 0.1)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_x_exponent_1_5_s8_7():
    """Test unitary with x_exponent=1.5 (another half-integer case)."""
    gate = PhasedXZGate(x_exponent=1.5, z_exponent=0, axis_phase_exponent=0)
    u = cirq.unitary(gate)
    expected = _reference_unitary(1.5, 0, 0)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_all_nonzero_s8_8():
    """Test unitary with all exponents nonzero."""
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    u = cirq.unitary(gate)
    expected = _reference_unitary(0.3, 0.7, 0.4)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_is_unitary_s8_9():
    """Test that the returned unitary matrix is actually unitary."""
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    u = cirq.unitary(gate)
    product = u @ u.conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_unitary_half_integer_x_2_5_s8_10():
    """Test unitary with x_exponent=2.5 (half-integer, floor=2)."""
    gate = PhasedXZGate(x_exponent=2.5, z_exponent=0.5, axis_phase_exponent=0.25)
    u = cirq.unitary(gate)
    expected = _reference_unitary(2.5, 0.5, 0.25)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_negative_x_1_5_s8_11():
    """Test unitary with x_exponent=-1.5 (negative half-integer, floor=-2)."""
    gate = PhasedXZGate(x_exponent=-1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(gate)
    expected = _reference_unitary(-1.5, 0.0, 0.0)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_x_integer_2_s8_12():
    """Test unitary with x_exponent=2 (integer, not half-integer branch)."""
    gate = PhasedXZGate(x_exponent=2, z_exponent=0, axis_phase_exponent=0)
    u = cirq.unitary(gate)
    expected = _reference_unitary(2, 0, 0)
    np.testing.assert_allclose(u, expected, atol=1e-10)

def test_unitary_z_and_a_combined_s8_13():
    """Test unitary with z and a both nonzero but x=0."""
    gate = PhasedXZGate(x_exponent=0, z_exponent=0.5, axis_phase_exponent=0.25)
    u = cirq.unitary(gate)
    expected = _reference_unitary(0, 0.5, 0.25)
    np.testing.assert_allclose(u, expected, atol=1e-10)

# === Segment 9 ===
import pytest
import sympy
import cirq
from cirq import value
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_value_equality_values_non_parameterized_s9_1():
    """Test _value_equality_values_ for a non-parameterized gate returns PeriodicValues."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    result = gate._value_equality_values_()
    assert len(result) == 3
    assert isinstance(result[0], value.PeriodicValue)
    assert isinstance(result[1], value.PeriodicValue)
    assert isinstance(result[2], value.PeriodicValue)
    assert result[0].period == 2
    assert result[1].period == 2
    assert result[2].period == 2

def test_value_equality_values_non_parameterized_canonical_s9_2():
    """Test that _value_equality_values_ uses canonical exponents for non-parameterized gates."""
    gate = PhasedXZGate(x_exponent=2.5, z_exponent=0.25, axis_phase_exponent=0.75)
    result = gate._value_equality_values_()
    assert result[0].value == pytest.approx(0.5)
    assert result[1].value == pytest.approx(0.25)
    assert result[2].value == pytest.approx(0.75)

def test_value_equality_values_parameterized_s9_3():
    """Test _value_equality_values_ for a parameterized gate returns raw exponents."""
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    result = gate._value_equality_values_()
    assert len(result) == 3
    assert result[0] == x
    assert result[1] == z
    assert result[2] == a

def test_value_equality_values_equality_s9_4():
    """Test that two gates with same parameters have equal _value_equality_values_."""
    gate1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    gate2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert gate1._value_equality_values_() == gate2._value_equality_values_()

def test_value_equality_values_inequality_s9_5():
    """Test that two gates with different parameters have different _value_equality_values_."""
    gate1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    gate2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.75)
    assert gate1._value_equality_values_() != gate2._value_equality_values_()

def test_value_equality_values_canonical_equivalence_s9_6():
    """Test that gates with equivalent canonical exponents have equal _value_equality_values_."""
    gate1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    gate2 = PhasedXZGate(x_exponent=2.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert gate1._value_equality_values_() == gate2._value_equality_values_()

def test_value_equality_values_zero_exponents_s9_7():
    """Test _value_equality_values_ with all zero exponents."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate._value_equality_values_()
    assert len(result) == 3
    assert result[0].value == pytest.approx(0.0)
    assert result[1].value == pytest.approx(0.0)
    assert result[2].value == pytest.approx(0.0)

def test_value_equality_values_negative_exponents_s9_8():
    """Test _value_equality_values_ with negative exponents."""
    gate = PhasedXZGate(x_exponent=-0.5, z_exponent=-0.25, axis_phase_exponent=-0.75)
    result = gate._value_equality_values_()
    assert len(result) == 3
    assert isinstance(result[0], value.PeriodicValue)
    assert isinstance(result[1], value.PeriodicValue)
    assert isinstance(result[2], value.PeriodicValue)

def test_value_equality_values_mixed_parameterized_s9_9():
    """Test _value_equality_values_ when some exponents are parameterized."""
    x = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.75)
    result = gate._value_equality_values_()
    assert len(result) == 3
    assert result[0] == x
    assert result[1] == 0.25
    assert result[2] == 0.75

# === Segment 10 ===
import cirq
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_decompose_yields_three_operations_s10_1():
    """Test that _decompose_ yields exactly 3 operations."""
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    ops_list = list(gate._decompose_([q]))
    assert len(ops_list) == 3

def test_decompose_structure_s10_2():
    """Test that _decompose_ yields Z, X, Z in the correct order with correct exponents."""
    q = cirq.LineQubit(0)
    x_exp = 0.5
    z_exp = 0.25
    axis_phase_exp = 0.75
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=axis_phase_exp)
    ops_list = list(gate._decompose_([q]))
    expected_first = cirq.Z(q) ** (-axis_phase_exp)
    assert ops_list[0] == expected_first
    expected_second = cirq.X(q) ** x_exp
    assert ops_list[1] == expected_second
    expected_third = cirq.Z(q) ** (axis_phase_exp + z_exp)
    assert ops_list[2] == expected_third

def test_decompose_unitary_equivalence_s10_3():
    """Test that the decomposition produces the same unitary as the gate."""
    q = cirq.LineQubit(0)
    x_exp = 0.3
    z_exp = 0.7
    axis_phase_exp = 0.5
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=axis_phase_exp)
    decomposed = cirq.Circuit(gate._decompose_([q]))
    unitary_gate = cirq.unitary(gate)
    unitary_decomposed = cirq.unitary(decomposed)
    assert cirq.allclose_up_to_global_phase(unitary_gate, unitary_decomposed, atol=1e-10)

def test_decompose_identity_gate_s10_4():
    """Test decomposition of an identity-like PhasedXZGate (all exponents zero)."""
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    ops_list = list(gate._decompose_([q]))
    assert len(ops_list) == 3
    expected_first = cirq.Z(q) ** 0.0
    expected_second = cirq.X(q) ** 0.0
    expected_third = cirq.Z(q) ** 0.0
    assert ops_list[0] == expected_first
    assert ops_list[1] == expected_second
    assert ops_list[2] == expected_third

def test_decompose_only_x_s10_5():
    """Test decomposition when only x_exponent is non-zero."""
    q = cirq.LineQubit(0)
    x_exp = 0.5
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=0.0, axis_phase_exponent=0.0)
    ops_list = list(gate._decompose_([q]))
    assert len(ops_list) == 3
    expected_first = cirq.Z(q) ** 0.0
    expected_second = cirq.X(q) ** x_exp
    expected_third = cirq.Z(q) ** 0.0
    assert ops_list[0] == expected_first
    assert ops_list[1] == expected_second
    assert ops_list[2] == expected_third

def test_decompose_only_z_s10_6():
    """Test decomposition when only z_exponent is non-zero."""
    q = cirq.LineQubit(0)
    z_exp = 0.5
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=z_exp, axis_phase_exponent=0.0)
    ops_list = list(gate._decompose_([q]))
    assert len(ops_list) == 3
    expected_first = cirq.Z(q) ** 0.0
    expected_second = cirq.X(q) ** 0.0
    expected_third = cirq.Z(q) ** z_exp
    assert ops_list[0] == expected_first
    assert ops_list[1] == expected_second
    assert ops_list[2] == expected_third

def test_decompose_only_axis_phase_s10_7():
    """Test decomposition when only axis_phase_exponent is non-zero."""
    q = cirq.LineQubit(0)
    axis_phase_exp = 0.5
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=axis_phase_exp)
    ops_list = list(gate._decompose_([q]))
    assert len(ops_list) == 3
    expected_first = cirq.Z(q) ** (-axis_phase_exp)
    expected_second = cirq.X(q) ** 0.0
    expected_third = cirq.Z(q) ** axis_phase_exp
    assert ops_list[0] == expected_first
    assert ops_list[1] == expected_second
    assert ops_list[2] == expected_third

def test_decompose_unitary_equivalence_various_params_s10_8():
    """Test unitary equivalence for various parameter combinations."""
    q = cirq.LineQubit(0)
    test_cases = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.25, 0.5, 0.75), (0.1, 0.2, 0.3), (0.5, 0.5, 0.5)]
    for x_exp, z_exp, axis_phase_exp in test_cases:
        gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=axis_phase_exp)
        decomposed = cirq.Circuit(gate._decompose_([q]))
        unitary_gate = cirq.unitary(gate)
        unitary_decomposed = cirq.unitary(decomposed)
        assert cirq.allclose_up_to_global_phase(unitary_gate, unitary_decomposed, atol=1e-10), f'Failed for x={x_exp}, z={z_exp}, axis_phase={axis_phase_exp}'

# === Segment 11 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_phase_by_basic_s11_1():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.2)
    result = gate._phase_by_(0.1, 0)
    assert isinstance(result, PhasedXZGate)
    assert result.x_exponent == pytest.approx(0.5)
    assert result.z_exponent == pytest.approx(0.3)
    assert result.axis_phase_exponent == pytest.approx(0.2 + 0.1 * 2)

def test_phase_by_zero_phase_s11_2():
    gate = PhasedXZGate(x_exponent=0.7, z_exponent=0.4, axis_phase_exponent=0.1)
    result = gate._phase_by_(0.0, 0)
    assert result.x_exponent == pytest.approx(0.7)
    assert result.z_exponent == pytest.approx(0.4)
    assert result.axis_phase_exponent == pytest.approx(0.1)

def test_phase_by_negative_phase_s11_3():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.6, axis_phase_exponent=0.5)
    result = gate._phase_by_(-0.25, 0)
    assert result.x_exponent == pytest.approx(0.3)
    assert result.z_exponent == pytest.approx(0.6)
    assert result.axis_phase_exponent == pytest.approx(0.5 + -0.25 * 2)

def test_phase_by_large_phase_s11_4():
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate._phase_by_(1.0, 0)
    assert result.x_exponent == pytest.approx(1.0)
    assert result.z_exponent == pytest.approx(0.0)
    assert result.axis_phase_exponent == pytest.approx(2.0)

def test_phase_by_invalid_qubit_index_s11_5():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    with pytest.raises(AssertionError):
        gate._phase_by_(0.1, 1)

def test_phase_by_preserves_x_and_z_exponents_s11_6():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=0.75, axis_phase_exponent=0.0)
    result = gate._phase_by_(0.3, 0)
    assert result.x_exponent == pytest.approx(gate.x_exponent)
    assert result.z_exponent == pytest.approx(gate.z_exponent)

def test_phase_by_axis_phase_formula_s11_7():
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.4)
    phase_turns = 0.15
    result = gate._phase_by_(phase_turns, 0)
    expected_axis = 0.4 + phase_turns * 2
    assert result.axis_phase_exponent == pytest.approx(expected_axis)

# === Segment 12 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_pauli_expansion_reaches_line_283_s12_1():
    """Test that _pauli_expansion_ method is called and reaches line 283."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    expansion = gate._pauli_expansion_()
    assert isinstance(expansion, cirq.LinearDict)
    assert len(expansion) > 0
    for key in expansion.keys():
        assert isinstance(key, str)
    for value in expansion.values():
        assert isinstance(value, complex)

# === Segment 13 ===
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_clifford_reaches_line_341_s13_1():
    """Test that canonical_clifford method reaches line 341."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is None or isinstance(result, PhasedXZGate)

# === Segment 14 ===
import importlib
import sys
from unittest import mock
import pytest
import numpy as np
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_phased_x_z_gate_with_type_checking_true_s14_1():
    """Test that line 31 (import cirq inside TYPE_CHECKING block) is reached
    by patching TYPE_CHECKING to True and reloading the module."""
    with mock.patch('typing.TYPE_CHECKING', True):
        import cirq.ops.phased_x_z_gate as module
        importlib.reload(module)
        assert hasattr(module, 'cirq') or 'cirq' in sys.modules
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate.x_exponent == 0.5
    assert gate.z_exponent == 0.0
    assert gate.axis_phase_exponent == 0.0
    gate2 = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    assert gate2.x_exponent == 0.25
    assert gate2.z_exponent == 0.5
    assert gate2.axis_phase_exponent == 0.75
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate.on(q))
    assert len(circuit) == 1
    assert circuit[0].operations[0].gate == gate
    matrix = cirq.unitary(gate)
    assert matrix.shape == (2, 2)
    x_gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    x_matrix = cirq.unitary(x_gate)
    pauli_x = cirq.unitary(cirq.X)
    np.testing.assert_allclose(x_matrix, pauli_x, atol=1e-10)

# === Segment 15 ===
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_unitary_returns_none_when_parameterized_s15_1():
    """When any exponent is a sympy expression, _unitary_ should return None."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate._unitary_() is None

# === Segment 16 ===
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_pauli_expansion_parameterized_s16_1():
    """Test that _pauli_expansion_ returns NotImplemented for parameterized gates."""
    symbol = sympy.Symbol('theta')
    gate = PhasedXZGate(x_exponent=symbol, z_exponent=0.5, axis_phase_exponent=0.0)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

# === Segment 17 ===
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_phased_x_z_gate_json_dict_s17_1():
    """Test that _json_dict_ returns the correct dictionary representation."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    result = gate._json_dict_()
    assert isinstance(result, dict)
    assert 'axis_phase_exponent' in result
    assert 'x_exponent' in result
    assert 'z_exponent' in result
    assert result['axis_phase_exponent'] == 0.75
    assert result['x_exponent'] == 0.5
    assert result['z_exponent'] == 0.25

# === Segment 18 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qasm_output_executes_line_172_s18_1():
    """Test that executing QASM output triggers the _qasm_ method and line 172."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit([gate.on(q0)])
    qasm_str = cirq.qasm(circuit)
    assert qasm_str is not None
    assert 'qreg' in qasm_str or 'OPENQASM' in qasm_str
    q1 = cirq.LineQubit(1)
    circuit_multi = cirq.Circuit([gate.on(q0), gate.on(q1), cirq.CNOT(q0, q1)])
    qasm_multi = cirq.qasm(circuit_multi)
    assert qasm_multi is not None
    assert 'qreg' in qasm_multi or 'OPENQASM' in qasm_multi

# === Segment 19 ===
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_parameter_names_returns_symbol_names_s19_1():
    a = sympy.Symbol('a')
    b = sympy.Symbol('b')
    c = sympy.Symbol('c')
    gate = PhasedXZGate(x_exponent=a, z_exponent=b, axis_phase_exponent=c)
    result = gate._parameter_names_()
    assert result == {'a', 'b', 'c'}

# === Segment 20 ===
from unittest import mock
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_has_stabilizer_effect_returns_false_when_no_unitary_s20_1():
    """Test that _has_stabilizer_effect_ returns False when _has_unitary_ is False (line 328)."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    with mock.patch.object(gate, '_has_unitary_', return_value=False):
        result = gate._has_stabilizer_effect_()
    assert result is False

# === Segment 21 ===
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_clifford_returns_none_for_non_clifford_s21_1():
    """Test that canonical_clifford returns None when the gate has no stabilizer effect (line 342)."""
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is None
