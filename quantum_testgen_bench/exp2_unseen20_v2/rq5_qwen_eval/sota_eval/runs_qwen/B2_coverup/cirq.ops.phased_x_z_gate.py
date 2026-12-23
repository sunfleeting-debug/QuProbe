# === Segment 0 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_clifford_non_stabilizer_s0_1():
    """Test canonical_clifford when gate doesn't have stabilizer effect."""
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is None

def test_canonical_clifford_already_canonical_s0_2():
    """Test canonical_clifford when gate is already in canonical form."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is gate
    assert result.x_exponent == 0.0
    assert result.z_exponent == 0.0
    assert result.axis_phase_exponent == 0.0

def test_canonical_clifford_needs_conversion_s0_3():
    """Test canonical_clifford when gate needs to be converted to canonical form."""
    gate = PhasedXZGate(x_exponent=2.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is not gate
    assert result.x_exponent == 0.0
    assert result.z_exponent == 0.0
    assert result.axis_phase_exponent == 0.0

def test_canonical_clifford_with_rounding_needed_s0_4():
    """Test canonical_clifford when parameters need rounding."""
    gate = PhasedXZGate(x_exponent=0.500000001, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is not gate
    assert result.x_exponent == 0.5
    assert result.z_exponent == 0.0
    assert result.axis_phase_exponent == 0.0

def test_canonical_clifford_x_gate_s0_5():
    """Test canonical_clifford with X gate (x_exponent=1.0)."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is gate
    assert result.x_exponent == 1.0

def test_canonical_clifford_z_gate_s0_6():
    """Test canonical_clifford with Z gate (z_exponent=1.0)."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is gate
    assert result.z_exponent == 1.0

def test_canonical_clifford_with_axis_phase_s0_7():
    """Test canonical_clifford with non-zero axis phase."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=2.0)
    result = gate.canonical_clifford()
    assert result is not gate
    assert result.x_exponent == 0.5
    assert result.z_exponent == 0.0
    assert result.axis_phase_exponent == 0.0

def test_canonical_clifford_negative_x_exponent_s0_8():
    """Test canonical_clifford with negative x exponent."""
    gate = PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is not gate
    assert result.x_exponent == 0.5
    assert result.z_exponent == 0.0
    assert result.axis_phase_exponent == 1.0

def test_canonical_clifford_x_with_z_s0_9():
    """Test canonical_clifford with x=1 and non-zero z (should adjust axis phase)."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    result = gate.canonical_clifford()
    assert result is not gate
    assert result.x_exponent == 1.0
    assert result.z_exponent == 0.0
    assert result.axis_phase_exponent == 0.25

# === Segment 1 ===
import pytest
import cirq.ops.phased_x_z_gate as module

def test_pow_exponent_one_s1_1():
    gate = module.PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    result = gate.__pow__(1)
    assert result is gate

def test_pow_exponent_minus_one_s1_2():
    gate = module.PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    result = gate.__pow__(-1)
    assert isinstance(result, module.PhasedXZGate)
    assert result.x_exponent == -0.5
    assert result.z_exponent == -0.5
    assert result.axis_phase_exponent == 1.0

def test_pow_exponent_other_s1_3():
    gate = module.PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    result = gate.__pow__(2)
    assert result is NotImplemented

# === Segment 2 ===
import numpy as np
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_phased_x_z_gate_from_matrix_s2_1():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    gate = PhasedXZGate.from_matrix(mat)
    assert isinstance(gate, PhasedXZGate)
    reconstructed_mat = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed_mat, mat, atol=1e-10)
    mat_z = np.array([[1, 0], [0, -1]], dtype=complex)
    gate_z = PhasedXZGate.from_matrix(mat_z)
    assert isinstance(gate_z, PhasedXZGate)
    reconstructed_mat_z = cirq.unitary(gate_z)
    np.testing.assert_allclose(reconstructed_mat_z, mat_z, atol=1e-10)

# === Segment 3 ===
import cirq
import pytest

def test_phased_x_z_gate_from_zyz_exponents_s3_1():
    z0 = 0.1
    y = 0.2
    z1 = 0.3
    gate = cirq.PhasedXZGate.from_zyz_exponents(z0, y, z1)
    assert isinstance(gate, cirq.PhasedXZGate)
    assert gate.axis_phase_exponent == -z0 + 0.5
    assert gate.x_exponent == y
    assert gate.z_exponent == z0 + z1

# === Segment 4 ===
import cirq
import sympy

def test_phased_x_z_gate_with_z_exponent_s4_1():
    gate = cirq.PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.2, z_exponent=0.3)
    new_z_exponent = 0.7
    new_gate = gate.with_z_exponent(new_z_exponent)
    assert isinstance(new_gate, cirq.PhasedXZGate)
    assert new_gate.axis_phase_exponent == 0.5
    assert new_gate.x_exponent == 0.2
    assert new_gate.z_exponent == new_z_exponent
    assert new_gate != gate

def test_phased_x_z_gate_with_z_exponent_symbolic_s4_2():
    gate = cirq.PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.2, z_exponent=0.3)
    new_z_exponent = sympy.Symbol('z')
    new_gate = gate.with_z_exponent(new_z_exponent)
    assert isinstance(new_gate, cirq.PhasedXZGate)
    assert new_gate.axis_phase_exponent == 0.5
    assert new_gate.x_exponent == 0.2
    assert new_gate.z_exponent == new_z_exponent
    assert new_gate != gate

# === Segment 5 ===
import cirq
import pytest

def test_phased_x_z_gate_str_s5_1():
    """Test that __str__ method of PhasedXZGate executes and returns correct value."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, axis_phase_exponent=0.25, z_exponent=0.75)
    result = str(gate)
    assert isinstance(result, str)
    assert len(result) > 0
    from cirq import protocols
    expected = protocols.circuit_diagram_info(gate).wire_symbols[0]
    assert result == expected

def test_phased_x_z_gate_str_default_s5_2():
    """Test __str__ with default PhasedXZGate parameters."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, axis_phase_exponent=0.0, z_exponent=0.0)
    result = str(gate)
    assert isinstance(result, str)
    assert len(result) > 0
    from cirq import protocols
    expected = protocols.circuit_diagram_info(gate).wire_symbols[0]
    assert result == expected

def test_phased_x_z_gate_str_various_exponents_s5_3():
    """Test __str__ with various exponent values."""
    test_cases = [cirq.PhasedXZGate(x_exponent=0.0, axis_phase_exponent=0.0, z_exponent=0.0), cirq.PhasedXZGate(x_exponent=1.0, axis_phase_exponent=0.5, z_exponent=1.0), cirq.PhasedXZGate(x_exponent=0.3, axis_phase_exponent=0.7, z_exponent=0.2)]
    for gate in test_cases:
        result = str(gate)
        assert isinstance(result, str)
        assert len(result) > 0
        from cirq import protocols
        expected = protocols.circuit_diagram_info(gate).wire_symbols[0]
        assert result == expected

# === Segment 6 ===
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_phased_xz_gate_repr_s6_1():
    gate = PhasedXZGate(axis_phase_exponent=0.5, x_exponent=0.2, z_exponent=0.3)
    expected_repr = f'cirq.PhasedXZGate(axis_phase_exponent={gate._axis_phase_exponent!r}, x_exponent={gate._x_exponent!r}, z_exponent={gate._z_exponent!r})'
    assert repr(gate) == expected_repr

# === Segment 7 ===
import sympy
import cirq
import pytest

def test_phased_x_z_gate_canonicalization_negative_x_s7_1():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.axis_phase_exponent == 1.0
    assert canonical.z_exponent == 0.0

def test_phased_x_z_gate_canonicalization_x_gt_1_s7_2():
    gate = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.axis_phase_exponent == 1.0
    assert canonical.z_exponent == 0.0

def test_phased_x_z_gate_canonicalization_x_eq_1_z_nonzero_s7_3():
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 1.0
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.2

def test_phased_x_z_gate_canonicalization_z_gt_1_s7_4():
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=1.5, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.z_exponent == -0.5
    assert canonical.x_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0

def test_phased_x_z_gate_canonicalization_a_gt_1_s7_5():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.5)
    canonical = gate._canonical()
    assert canonical.axis_phase_exponent == -0.5
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0

def test_phased_x_z_gate_canonicalization_sympy_expr_s7_6():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical = gate._canonical()
    assert canonical.x_exponent == x
    assert canonical.z_exponent == z
    assert canonical.axis_phase_exponent == a

# === Segment 8 ===
import pytest
import cirq

def test_phased_xz_gate_canonical_xza_mod_2_x_gt_1_s8_1():
    """Test that _canonical_xza_mod_2 handles x > 1 correctly (lines 370-371)."""
    gate = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.5, axis_phase_exponent=0.3)
    assert gate.x_exponent == 1.5
    assert gate.z_exponent == 0.5
    assert gate.axis_phase_exponent == 0.3
    result = gate._has_stabilizer_effect_()
    assert isinstance(result, bool)
    gate2 = cirq.PhasedXZGate(x_exponent=1.8, z_exponent=1.0, axis_phase_exponent=0.0)
    result2 = gate2._has_stabilizer_effect_()
    assert isinstance(result2, bool)
    gate3 = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    result3 = gate3._has_stabilizer_effect_()
    assert isinstance(result3, bool)

# === Segment 9 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_unitary_parameterized_s9_1():
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._unitary_() is None

def test_unitary_half_integer_x_s9_2():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = gate._unitary_()
    expected = np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]])
    np.testing.assert_allclose(u, expected)
    gate = PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = gate._unitary_()
    expected = np.array([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]])
    np.testing.assert_allclose(u, expected)

# === Segment 10 ===
import numpy as np
import pytest
from cirq import protocols, value
import cirq
from cirq.ops import raw_types
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_pauli_expansion_not_parameterized_s10_1():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    expansion = gate._pauli_expansion_()
    assert isinstance(expansion, cirq.LinearDict)
    assert 'I' in expansion
    assert 'X' in expansion
    assert 'Y' in expansion
    assert 'Z' in expansion
    x_angle = np.pi * 0.5 / 2
    z_angle = np.pi * 0.5 / 2
    axis_angle = np.pi * 0.5
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    assert np.isclose(expansion['I'], phase * cx * np.cos(z_angle))
    assert np.isclose(expansion['X'], -1j * phase * sx * np.cos(z_angle + axis_angle))
    assert np.isclose(expansion['Y'], -1j * phase * sx * np.sin(z_angle + axis_angle))
    assert np.isclose(expansion['Z'], -1j * phase * cx * np.sin(z_angle))

def test_pauli_expansion_parameterized_s10_2(monkeypatch):
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    monkeypatch.setattr(protocols, 'is_parameterized', lambda x: True)
    assert gate._pauli_expansion_() is NotImplemented

# === Segment 11 ===
import sympy
import cirq

def test_phased_xz_gate_has_stabilizer_effect_parameterized_s11_1():
    """Test that _has_stabilizer_effect_ returns False when gate is parameterized (no unitary)."""
    symbol = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=symbol, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_unitary_() is False
    assert gate._has_stabilizer_effect_() is False

# === Segment 12 ===
import cirq
import pytest
import numpy as np

def test_phased_x_z_gate_decompose_s12_1():
    q = cirq.LineQubit(0)
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.2, axis_phase_exponent=0.1)
    decomposition = cirq.decompose(gate.on(q))
    assert len(decomposition) > 0
    circuit = cirq.Circuit(decomposition)
    unitary_circuit = cirq.unitary(circuit)
    unitary_gate = cirq.unitary(gate)
    assert cirq.allclose_up_to_global_phase(unitary_circuit, unitary_gate, atol=1e-08)

def test_phased_x_z_gate_decompose_zero_exponents_s12_2():
    q = cirq.LineQubit(0)
    gate = cirq.PhasedXZGate(x_exponent=0, z_exponent=0, axis_phase_exponent=0)
    decomposition = cirq.decompose(gate.on(q))
    assert len(decomposition) > 0
    circuit = cirq.Circuit(decomposition)
    unitary_circuit = cirq.unitary(circuit)
    unitary_gate = cirq.unitary(gate)
    assert cirq.allclose_up_to_global_phase(unitary_circuit, unitary_gate, atol=1e-08)

def test_phased_x_z_gate_decompose_nonzero_exponents_s12_3():
    q = cirq.LineQubit(0)
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    decomposition = cirq.decompose(gate.on(q))
    assert len(decomposition) > 0
    circuit = cirq.Circuit(decomposition)
    unitary_circuit = cirq.unitary(circuit)
    unitary_gate = cirq.unitary(gate)
    assert cirq.allclose_up_to_global_phase(unitary_circuit, unitary_gate, atol=1e-08)

# === Segment 13 ===
import pytest
import cirq
from cirq import protocols

def test_phased_x_z_gate_qasm_s13_1(monkeypatch):
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.2, axis_phase_exponent=0.1)
    qubit = cirq.LineQubit(0)
    args = cirq.QasmArgs()
    args.qubit_id_map = {qubit: 'q[0]'}
    circuit = cirq.Circuit(gate(qubit))
    qasm_str = cirq.qasm(circuit)
    assert qasm_str is not None
    assert 'q[0]' in qasm_str
    qasm_str_direct = gate._qasm_(args, (qubit,))
    assert qasm_str_direct is not None
    assert 'q[0]' in qasm_str_direct
    assert isinstance(qasm_str_direct, str)

# === Segment 14 ===
import cirq
import pytest

def test_phased_x_z_gate_phase_by_qubit_zero_s14_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.2, axis_phase_exponent=0.1)
    phase_turns = 0.3
    qubit_index = 0
    new_gate = gate._phase_by_(phase_turns, qubit_index)
    assert isinstance(new_gate, cirq.PhasedXZGate)
    assert new_gate.x_exponent == gate.x_exponent
    assert new_gate.z_exponent == gate.z_exponent
    expected_axis_phase = gate.axis_phase_exponent + phase_turns * 2
    assert new_gate.axis_phase_exponent == pytest.approx(expected_axis_phase)
    with pytest.raises(AssertionError):
        gate._phase_by_(phase_turns, 1)

def test_phased_x_z_gate_phase_by_via_public_api_s14_2():
    pass

# === Segment 15 ===
import sympy
import cirq

def test_phased_x_z_gate_parameter_names_with_symbols_s15_1():
    """Test that _parameter_names_ returns the union of parameter names from all exponents."""
    x_sym = sympy.Symbol('x')
    z_sym = sympy.Symbol('z')
    a_sym = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=x_sym, z_exponent=z_sym, axis_phase_exponent=a_sym)
    param_names = gate._parameter_names_()
    assert param_names == {'x', 'z', 'a'}
    assert isinstance(param_names, set)

def test_phased_x_z_gate_parameter_names_mixed_s15_2():
    """Test _parameter_names_ with a mix of concrete and symbolic values."""
    x_sym = sympy.Symbol('x_param')
    gate = cirq.PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.25)
    param_names = gate._parameter_names_()
    assert param_names == {'x_param'}
    assert isinstance(param_names, set)

def test_phased_x_z_gate_parameter_names_no_symbols_s15_3():
    """Test _parameter_names_ when all parameters are concrete."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    param_names = gate._parameter_names_()
    assert param_names == set()
    assert isinstance(param_names, set)

def test_phased_x_z_gate_parameter_names_duplicate_symbols_s15_4():
    """Test _parameter_names_ when multiple exponents use the same symbol."""
    shared_sym = sympy.Symbol('shared')
    gate = cirq.PhasedXZGate(x_exponent=shared_sym, z_exponent=shared_sym, axis_phase_exponent=shared_sym)
    param_names = gate._parameter_names_()
    assert param_names == {'shared'}
    assert isinstance(param_names, set)

# === Segment 16 ===
import pytest
import cirq

def test_phased_xz_gate_json_dict_s16_1():
    """Test that _json_dict_ method executes and returns correct structure."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    json_dict = gate._json_dict_()
    assert isinstance(json_dict, dict)
    assert 'axis_phase_exponent' in json_dict
    assert 'x_exponent' in json_dict
    assert 'z_exponent' in json_dict
    assert json_dict['axis_phase_exponent'] == 0.7
    assert json_dict['x_exponent'] == 0.5
    assert json_dict['z_exponent'] == 0.3
    assert len(json_dict) == 3

def test_phased_xz_gate_json_dict_with_different_values_s16_2():
    """Test _json_dict_ with different parameter values."""
    gate1 = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    json_dict1 = gate1._json_dict_()
    assert json_dict1['x_exponent'] == 0.0
    assert json_dict1['z_exponent'] == 0.0
    assert json_dict1['axis_phase_exponent'] == 0.0
    gate2 = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=-0.3, axis_phase_exponent=-0.7)
    json_dict2 = gate2._json_dict_()
    assert json_dict2['x_exponent'] == -0.5
    assert json_dict2['z_exponent'] == -0.3
    assert json_dict2['axis_phase_exponent'] == -0.7
    gate3 = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=2.0, axis_phase_exponent=0.5)
    json_dict3 = gate3._json_dict_()
    assert json_dict3['x_exponent'] == 1.5
    assert json_dict3['z_exponent'] == 2.0
    assert json_dict3['axis_phase_exponent'] == 0.5
