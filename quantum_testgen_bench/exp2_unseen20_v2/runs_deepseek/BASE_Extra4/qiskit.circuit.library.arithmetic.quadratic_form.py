from __future__ import annotations

# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _apply_gate_to_basis(gate, input_bits):
    """Apply gate to computational basis state |input_bits> on input register,
    result register initialized to |0...0>. Return statevector."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(input_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    return Statevector(qc)

def _expected_phase(quadratic, linear, offset, x, num_result_qubits):
    """Compute the expected phase 2*pi * f(x) / 2^num_result_qubits."""
    n = len(x)
    val = offset
    for j in range(n):
        val += linear[j] * x[j]
        for k in range(n):
            val += quadratic[j][k] * x[j] * x[k]
    return 2 * np.pi * val / 2 ** num_result_qubits

def test_required_result_qubits_small_positive_s0_1():
    assert QuadraticFormGate.required_result_qubits([], [1], 0) == 2

def test_required_result_qubits_larger_s0_2():
    assert QuadraticFormGate.required_result_qubits([], [3], 0) == 3

def test_required_result_qubits_negative_s0_3():
    assert QuadraticFormGate.required_result_qubits([], [-3], 0) == 3

def test_required_result_qubits_quadratic_s0_4():
    q = [[0, 1], [1, 0]]
    assert QuadraticFormGate.required_result_qubits(q, [], 0) == 3

def test_required_result_qubits_offset_s0_5():
    assert QuadraticFormGate.required_result_qubits([], [], 5) == 4

def test_required_result_qubits_mixed_s0_6():
    q = [[1, 2], [3, 4]]
    lin = [5, -6]
    off = -7
    assert QuadraticFormGate.required_result_qubits(q, lin, off) == 5

def test_required_result_qubits_static_matches_gate_s0_7():
    q = [[1, 0], [0, 1]]
    lin = [2, 3]
    off = 1
    assert QuadraticForm.required_result_qubits(q, lin, off) == QuadraticFormGate.required_result_qubits(q, lin, off)

def test_gate_mismatched_sizes_raises_s0_8():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1])

def test_gate_explicit_num_result_qubits_s0_9():
    gate = QuadraticFormGate(num_result_qubits=4, linear=[1])
    assert gate.num_result_qubits == 4
    assert gate.num_qubits == 1 + 4

def test_gate_attributes_stored_s0_10():
    q = [[1, 2], [3, 4]]
    lin = [5, 6]
    gate = QuadraticFormGate(quadratic=q, linear=lin, offset=7)
    assert gate.quadratic == q
    assert gate.linear == lin
    assert gate.offset == 7
    assert gate.num_input_qubits == 2

def test_gate_validate_parameter_scalar_s0_11():
    gate = QuadraticFormGate()
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(2)) == 2
    assert gate.validate_parameter(np.float64(1.5)) == 1.5

def test_gate_validate_parameter_sequence_s0_12():
    gate = QuadraticFormGate()
    seq = [1, 2, 3]
    assert gate.validate_parameter(seq) is seq
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested

def test_gate_validate_parameter_invalid_raises_s0_13():
    gate = QuadraticFormGate()
    with pytest.raises(CircuitError):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_gate_definition_structure_s0_14():
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_mismatched_raises_s0_15():
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1, 2], [3, 4]], linear=[1])

def test_quadratic_form_parameterized_without_num_result_raises_s0_16():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='parameterized'):
            QuadraticForm(linear=[theta])

def test_quadratic_form_parameterized_with_num_result_ok_s0_17():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, linear=[theta])
    assert qf.num_qubits == 1 + 3

def test_quadratic_form_required_result_qubits_static_s0_18():
    assert QuadraticForm.required_result_qubits([], [3], 0) == 3

def test_gate_definition_contains_qft_s0_19():
    gate = QuadraticFormGate(linear=[1])
    defn = gate.definition
    names = [inst.operation.name for inst in defn.data]
    assert any(('qft' in n.lower() for n in names))

def test_gate_definition_contains_phase_gates_s0_20():
    gate = QuadraticFormGate(linear=[1], offset=1)
    defn = gate.definition
    names = [inst.operation.name for inst in defn.data]
    assert 'p' in names
    assert 'cp' in names

def test_gate_no_phase_gates_when_zero_s0_21():
    gate = QuadraticFormGate(linear=[0], offset=0)
    defn = gate.definition
    names = [inst.operation.name for inst in defn.data]
    assert 'p' not in names
    assert 'cp' not in names
    assert 'mcp' not in names

def test_gate_num_qubits_consistency_s0_22():
    for n_res in [1, 2, 3, 4]:
        gate = QuadraticFormGate(num_result_qubits=n_res, linear=[1])
        assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
        assert gate.num_qubits == 1 + n_res

def test_gate_label_s0_23():
    gate = QuadraticFormGate(label='my_label')
    assert gate.label == 'my_label'

def test_gate_parameter_expression_accepted_s0_24():
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, linear=[theta])
    assert gate.num_qubits == 1 + 3
    assert isinstance(gate.linear[0], ParameterExpression)

def test_quadratic_form_little_endian_false_s0_25():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(linear=[1], little_endian=False)
    assert qf.num_qubits == 3

def test_gate_definition_qubit_count_s0_26():
    gate = QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    defn = gate.definition
    assert defn.num_qubits == gate.num_qubits
    assert defn.num_clbits == 0

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _apply_gate_to_basis_s1(gate, input_bits):
    """Apply gate to computational basis state |input_bits> on input register,
    result register initialized to |0...0>. Return statevector."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(input_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    return Statevector(qc)

def _expected_phase_s1(quadratic, linear, offset, x, num_result_qubits):
    """Compute the expected phase 2*pi * f(x) / 2^num_result_qubits."""
    n = len(x)
    val = offset
    for j in range(n):
        if j < len(linear):
            val += linear[j] * x[j]
        if j < len(quadratic):
            for k in range(n):
                if k < len(quadratic[j]):
                    val += quadratic[j][k] * x[j] * x[k]
    return 2 * np.pi * val / 2 ** num_result_qubits

def test_required_result_qubits_zero_s1_1():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1

def test_gate_default_construction_s1_2():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.label == 'Q(x)'

def test_quadratic_form_default_s1_3():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm()
    assert qf.num_qubits == 2
    assert qf.name == 'Q(x)'

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _expected_phase_s2(quadratic, linear, offset, x, num_result_qubits):
    n = len(x)
    val = offset
    for j in range(n):
        val += linear[j] * x[j]
        for k in range(n):
            val += quadratic[j][k] * x[j] * x[k]
    return 2 * np.pi * val / 2 ** num_result_qubits

def _apply_gate_to_basis_s2(gate, input_bits):
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(input_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    return Statevector(qc)

def test_quadratic_form_init_parameterized_raises_when_num_result_unspecified_s2_1():
    """Line 116/121: parameterized quadratic with num_result_qubits=None raises."""
    theta = Parameter('theta')
    quadratic = [[theta, 0], [0, 1]]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=quadratic)

def test_quadratic_form_init_parameterized_linear_raises_s2_2():
    theta = Parameter('theta')
    linear = [theta, 1.0]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=linear)

def test_quadratic_form_init_parameterized_offset_raises_s2_3():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=theta)

def test_quadratic_form_init_mismatching_sizes_raises_s2_4():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_quadratic_form_init_little_endian_true_matches_default_s2_5():
    qf_default = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0.5)
    qf_le = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0.5, little_endian=True)
    assert qf_default.num_qubits == qf_le.num_qubits

def test_quadratic_form_gate_validate_parameter_scalar_s2_6():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5

def test_quadratic_form_gate_validate_parameter_sequence_of_scalars_s2_7():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    seq = [1, 2, 3]
    assert gate.validate_parameter(seq) is seq

def test_quadratic_form_gate_validate_parameter_nested_sequence_s2_8():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested

def test_quadratic_form_gate_validate_parameter_invalid_nested_raises_s2_9():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_quadratic_form_gate_validate_parameter_falls_back_to_super_s2_10():
    """Line 321: non-sequence, non-scalar falls back to super().validate_parameter."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    theta = Parameter('theta')
    result = gate.validate_parameter(theta)
    assert isinstance(result, ParameterExpression)

def test_quadratic_form_gate_define_with_linear_none_s2_11():
    """_define with linear empty -> linear set to None (line 335)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_with_quadratic_none_s2_12():
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1, 2])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_with_both_none_s2_13():
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_required_result_qubits_s2_14():
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0, 1.0]
    offset = 0.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert isinstance(n, int)
    assert n >= 1

def test_quadratic_form_gate_mismatching_sizes_raises_s2_15():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_quadratic_form_gate_deduces_num_result_qubits_s2_16():
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    assert gate.num_result_qubits is not None
    assert gate.num_result_qubits >= 1
    assert gate.num_input_qubits == 2

def test_quadratic_form_gate_label_s2_17():
    gate = QuadraticFormGate(num_result_qubits=2, label='my_label')
    assert gate.label == 'my_label'

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _apply_gate_to_basis_s3(gate, input_bits):
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(input_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    return Statevector(qc)

def _expected_phase_s3(quadratic, linear, offset, x, num_result_qubits):
    n = len(x)
    val = offset
    for j in range(n):
        val += linear[j] * x[j]
        for k in range(n):
            val += quadratic[j][k] * x[j] * x[k]
    return 2 * np.pi * val / 2 ** num_result_qubits

def test_quadratic_form_parameterized_quadratic_raises_s3_1():
    """If num_result_qubits is None and quadratic is parameterized -> ValueError."""
    a = Parameter('a')
    quadratic = [[a, 0], [0, 1]]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=quadratic)

def test_quadratic_form_parameterized_linear_raises_s3_2():
    """If num_result_qubits is None and linear is parameterized -> ValueError."""
    b = Parameter('b')
    linear = [b, 1.0]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=linear)

def test_quadratic_form_parameterized_offset_raises_s3_3():
    """If num_result_qubits is None and offset is parameterized -> ValueError."""
    c = Parameter('c')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=c)

def test_quadratic_form_little_endian_structural_difference_s3_4():
    """The two endianness variants should produce different circuits."""
    kwargs = dict(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0.0)
    qf_le = QuadraticForm(little_endian=True, **kwargs)
    qf_be = QuadraticForm(little_endian=False, **kwargs)
    assert qf_le.num_qubits == qf_be.num_qubits
    assert qf_le.count_ops() != qf_be.count_ops() or qf_le != qf_be

def test_quadratic_form_gate_validate_parameter_accepts_number_s3_5():
    """A plain number is a valid _ValueType and returned as-is."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5

def test_quadratic_form_gate_validate_parameter_accepts_parameter_expression_s3_6():
    """A ParameterExpression is a valid _ValueType."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    p = Parameter('p')
    assert gate.validate_parameter(p) is p

def test_quadratic_form_gate_validate_parameter_accepts_sequence_of_numbers_s3_7():
    """A flat sequence of numbers is accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    seq = [1, 2, 3]
    assert gate.validate_parameter(seq) is seq

def test_quadratic_form_gate_validate_parameter_accepts_nested_sequence_s3_8():
    """A nested sequence of numbers is accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested

def test_quadratic_form_gate_validate_parameter_rejects_bad_nested_s3_9():
    """A nested sequence containing a non-number raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_quadratic_form_gate_validate_parameter_fallback_super_s3_10():
    """Line 321: a non-Sequence, non-_ValueType object falls back to super().

    A dict is not a Sequence and not a _ValueType, so it should reach the
    super().validate_parameter call. Gate.validate_parameter raises
    CircuitError for unsupported types.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    with pytest.raises(CircuitError):
        gate.validate_parameter({'a': 1})

def test_quadratic_form_gate_validate_parameter_fallback_super_object_s3_11():
    """Another non-Sequence object (a set) reaches the super() fallback."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    with pytest.raises(CircuitError):
        gate.validate_parameter({1, 2, 3})

def test_quadratic_form_gate_phase_encoding_small_s3_12():
    """Verify the gate encodes the quadratic form phase on basis states."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    offset = 0.0
    num_result_qubits = 3
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        sv = _apply_gate_to_basis_s3(gate, x)
        probs = np.abs(sv.data) ** 2
        idx = int(np.argmax(probs))
        result_val = idx >> n_in
        expected_phase = _expected_phase_s3(quadratic, linear, offset, x, num_result_qubits)
        expected_val = int(round(expected_phase / (2 * np.pi) * 2 ** num_result_qubits)) % 2 ** num_result_qubits
        assert result_val == expected_val, (x, result_val, expected_val)

def test_quadratic_form_gate_required_result_qubits_matches_s3_13():
    """required_result_qubits should be consistent with the gate's deduction."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    offset = 0.0
    expected = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_result_qubits == expected

def test_quadratic_form_gate_mismatched_sizes_raises_s3_14():
    """Mismatched quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1, 1])

def test_quadratic_form_mismatched_sizes_raises_s3_15():
    """QuadraticForm also raises on mismatched sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1, 1])

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def test_bext_r1_required_result_qubits_zero_inputs_s4_1():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticForm.required_result_qubits([], [], 0) == 1

def test_bext_r1_required_result_qubits_positive_only_s4_2():
    assert QuadraticFormGate.required_result_qubits([], [1, 1, 1, 1], 0) == 4
    assert QuadraticFormGate.required_result_qubits([], [], 7) == 4

def test_bext_r1_required_result_qubits_negative_only_s4_3():
    assert QuadraticFormGate.required_result_qubits([], [-1, -1, -1, -1], 0) == 3
    assert QuadraticFormGate.required_result_qubits([], [], -8) == 4

def test_bext_r1_required_result_qubits_quadratic_offdiag_s4_4():
    quad = [[0, 2], [3, 0]]
    assert QuadraticFormGate.required_result_qubits(quad, [], 0) == 4

def test_bext_r1_validate_parameter_scalar_types_s4_5():
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    p = Parameter('t')
    assert gate.validate_parameter(p) is p

def test_bext_r1_validate_parameter_sequence_flat_s4_6():
    gate = QuadraticFormGate(num_result_qubits=2)
    seq = [1, 2.0, np.int32(3)]
    out = gate.validate_parameter(seq)
    assert out is seq
    arr = np.array([1.0, 2.0])
    out_arr = gate.validate_parameter(arr)
    assert out_arr is arr

def test_bext_r1_validate_parameter_nested_valid_s4_7():
    gate = QuadraticFormGate(num_result_qubits=2)
    nested = [[1, 2], [3.0, 4.0]]
    out = gate.validate_parameter(nested)
    assert out is nested

def test_bext_r1_validate_parameter_nested_invalid_raises_s4_8():
    gate = QuadraticFormGate(num_result_qubits=2)
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_bext_r1_quadratic_form_gate_attributes_and_definition_s4_9():
    quad = [[1, 2], [3, 4]]
    lin = [5, 6]
    gate = QuadraticFormGate(quadratic=quad, linear=lin, offset=1.5)
    assert gate.num_input_qubits == 2
    assert gate.quadratic == quad
    assert gate.linear == lin
    assert gate.offset == 1.5
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_bext_r1_quadratic_form_gate_mismatched_sizes_raises_s4_10():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2]], linear=[1, 2, 3])

def test_bext_r1_quadratic_form_parameterized_requires_num_result_qubits_s4_11():
    p = Parameter('p')
    with pytest.raises(ValueError, match='number of result qubits'):
        QuadraticForm(quadratic=[[p, 0], [0, 0]], linear=[0, 0], offset=0)
    qc = QuadraticForm(num_result_qubits=3, quadratic=[[p, 0], [0, 0]], linear=[0, 0], offset=0)
    assert qc.num_qubits == 2 + 3

def test_bext_r1_quadratic_form_mismatched_sizes_raises_s4_12():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1, 2]], linear=[1, 2, 3])

def test_bext_r1_quadratic_form_little_endian_equivalence_s4_13():
    quad = [[1, 0], [0, 1]]
    lin = [1, 1]
    qc_le = QuadraticForm(quadratic=quad, linear=lin, offset=0, little_endian=True)
    qc_be = QuadraticForm(quadratic=quad, linear=lin, offset=0, little_endian=False)
    assert qc_le.num_qubits == qc_be.num_qubits
    op_le = Operator(qc_le)
    op_be = Operator(qc_be)
    assert op_le.dim == op_be.dim

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_bext_r2_validate_parameter_scalar_types_s5_1():
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(7)) == 7
    assert gate.validate_parameter(np.float64(1.25)) == 1.25
    p = Parameter('t')
    assert gate.validate_parameter(p) is p

def test_bext_r2_validate_parameter_flat_sequence_s5_2():
    gate = QuadraticFormGate(num_result_qubits=2)
    seq = [1, 2.0, np.int32(3)]
    out = gate.validate_parameter(seq)
    assert out is seq
    arr = np.array([1.0, 2.0])
    out_arr = gate.validate_parameter(arr)
    assert out_arr is arr

def test_bext_r2_validate_parameter_nested_sequence_s5_3():
    gate = QuadraticFormGate(num_result_qubits=2)
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested
    nested_param = [[Parameter('a'), 1], [2, Parameter('b')]]
    assert gate.validate_parameter(nested_param) is nested_param

def test_bext_r2_validate_parameter_invalid_raises_s5_4():
    gate = QuadraticFormGate(num_result_qubits=2)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['x', 'y'], [1, 2]])

def test_bext_r2_gate_mismatched_sizes_raises_s5_5():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_bext_r2_gate_defaults_and_attributes_s5_6():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_qubits == 2
    assert gate.label == 'Q(x)'
    gate2 = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=2, label='custom')
    assert gate2.num_input_qubits == 2
    assert gate2.num_result_qubits == 3
    assert gate2.num_qubits == 5
    assert gate2.label == 'custom'

def test_bext_r2_gate_define_consistency_s5_7():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits
    gate._define()
    assert gate.definition.num_qubits == gate.num_qubits

def test_bext_r2_quadratic_form_parameterized_requires_num_result_qubits_s5_8():
    p = Parameter('p')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[p, 0], [0, 1]], linear=[1, 1])
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=[p, 1])
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=p)
    qc = QuadraticForm(num_result_qubits=2, linear=[p, 1])
    assert qc.num_qubits == 4
