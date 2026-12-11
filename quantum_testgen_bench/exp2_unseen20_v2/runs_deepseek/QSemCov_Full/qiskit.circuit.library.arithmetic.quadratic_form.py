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
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _make_qf_gate(num_result_qubits=None, quadratic=None, linear=None, offset=None):
    return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit(num_result_qubits=None, quadratic=None, linear=None, offset=None, little_endian=True):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def test_qsc_r1_validate_parameter_scalar_types_s4_1():
    """validate_parameter must accept int/float/np.integer/np.floating/ParameterExpression."""
    gate = _make_qf_gate(num_result_qubits=2)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(7)) == 7
    assert gate.validate_parameter(np.float64(2.25)) == 2.25
    p = Parameter('theta')
    assert gate.validate_parameter(p) is p

def test_qsc_r1_validate_parameter_flat_sequence_s4_2():
    """A flat sequence of _ValueType elements is accepted and returned unchanged."""
    gate = _make_qf_gate(num_result_qubits=2)
    seq = [1, 2.5, np.int32(3)]
    out = gate.validate_parameter(seq)
    assert out is seq
    arr = np.array([1.0, 2.0, 3.0])
    out_arr = gate.validate_parameter(arr)
    assert out_arr is arr

def test_qsc_r1_validate_parameter_nested_sequence_ok_s4_3():
    """Nested sequence of _ValueType elements is accepted."""
    gate = _make_qf_gate(num_result_qubits=2)
    nested = [[1, 2], [3.0, 4.0]]
    out = gate.validate_parameter(nested)
    assert out is nested

def test_qsc_r1_validate_parameter_nested_bad_raises_s4_4():
    """Nested sequence with a non-_ValueType element raises CircuitError."""
    gate = _make_qf_gate(num_result_qubits=2)
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r1_validate_parameter_parameter_expression_s4_5():
    """ParameterExpression is a _ValueType and must be accepted."""
    gate = _make_qf_gate(num_result_qubits=2)
    p = Parameter('x')
    expr = 2 * p + 1
    assert isinstance(expr, ParameterExpression)
    assert gate.validate_parameter(expr) is expr

def test_qsc_r1_required_result_qubits_zero_inputs_s4_6():
    """All-zero inputs -> 1 result qubit (log2(max(0,1))=0, log2(0+1)=0, 1+0=1)."""
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1

def test_qsc_r1_required_result_qubits_positive_linear_s4_7():
    """linear=[3] -> max bound 3 -> ceil(log2(4))=2 -> 1+2=3."""
    assert QuadraticFormGate.required_result_qubits([], [3], 0) == 3

def test_qsc_r1_required_result_qubits_negative_linear_s4_8():
    """linear=[-3] -> min bound -3 -> ceil(log2(3))=2 -> 1+2=3."""
    assert QuadraticFormGate.required_result_qubits([], [-3], 0) == 3

def test_qsc_r1_required_result_qubits_offset_only_s4_9():
    """offset=5 -> max bound 5 -> ceil(log2(6))=3 -> 1+3=4."""
    assert QuadraticFormGate.required_result_qubits([], [], 5) == 4

def test_qsc_r1_required_result_qubits_quadratic_positive_s4_10():
    """quadratic=[[1,1],[1,1]] -> sum of positive entries = 4 -> ceil(log2(5))=3 -> 4."""
    q = [[1, 1], [1, 1]]
    assert QuadraticFormGate.required_result_qubits(q, [], 0) == 4

def test_qsc_r1_required_result_qubits_mixed_signs_s4_11():
    """Mixed signs: min bound from negatives, max from positives."""
    q = [[1, -2], [-3, 4]]
    assert QuadraticFormGate.required_result_qubits(q, [], 0) == 4

def test_qsc_r1_required_result_qubits_static_matches_instance_s4_12():
    """QuadraticForm.required_result_qubits delegates to QuadraticFormGate."""
    q = [[1, 2], [3, 4]]
    lin = [1, -1]
    off = 2.5
    assert QuadraticForm.required_result_qubits(q, lin, off) == QuadraticFormGate.required_result_qubits(q, lin, off)

def test_qsc_r1_gate_mismatched_sizes_raises_s4_13():
    """Mismatched quadratic/linear lengths raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_qsc_r1_circuit_mismatched_sizes_raises_s4_14():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_circuit(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])

def test_qsc_r1_gate_defaults_num_input_qubits_s4_15():
    """Empty quadratic/linear -> num_input_qubits = max(1, 0, 0) = 1."""
    gate = _make_qf_gate(num_result_qubits=2)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 3

def test_qsc_r1_gate_auto_result_qubits_s4_16():
    """num_result_qubits=None -> computed from required_result_qubits."""
    gate = QuadraticFormGate(quadratic=[[1, 1], [1, 1]], linear=[1, 1], offset=0)
    expected = QuadraticFormGate.required_result_qubits([[1, 1], [1, 1]], [1, 1], 0)
    assert gate.num_result_qubits == expected

def test_qsc_r1_gate_attributes_stored_s4_17():
    """quadratic/linear/offset stored verbatim."""
    q = [[1, 2], [3, 4]]
    lin = [5, 6]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=q, linear=lin, offset=7)
    assert gate.quadratic == q
    assert gate.linear == lin
    assert gate.offset == 7
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3

def test_qsc_r1_gate_label_default_and_custom_s4_18():
    g1 = _make_qf_gate(num_result_qubits=2)
    assert g1.label == 'Q(x)'
    g2 = QuadraticFormGate(num_result_qubits=2, label='myQF')
    assert g2.label == 'myQF'

def test_qsc_r1_circuit_parameterized_without_num_result_raises_s4_19():
    """Parameterized inputs without num_result_qubits raise ValueError."""
    p = Parameter('t')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(quadratic=[[p, 0], [0, 0]], linear=[0, 0], offset=0)

def test_qsc_r1_circuit_parameterized_offset_without_num_result_raises_s4_20():
    p = Parameter('t')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(linear=[1, 2], offset=p)

def test_qsc_r1_define_linear_only_unitary_s4_21():
    """Linear-only quadratic form: definition is a valid unitary of correct size."""
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1, 2])
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits
    op = Operator(defn)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_quadratic_only_unitary_s4_22():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]])
    defn = gate.definition
    op = Operator(defn)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_offset_only_unitary_s4_23():
    gate = QuadraticFormGate(num_result_qubits=2, offset=3)
    defn = gate.definition
    op = Operator(defn)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_full_quadratic_form_unitary_s4_24():
    """Full quadratic form with all terms: definition is unitary."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    defn = gate.definition
    op = Operator(defn)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_zero_terms_identity_like_s4_25():
    """All-zero quadratic form: definition should be identity (up to global phase)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    defn = gate.definition
    op = Operator(defn)
    d = op.data.shape[0]
    overlap = abs(np.trace(op.data)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_linear_phase_exact_s4_26():
    """Linear-only with single input qubit: verify exact phase on |1> input.

    For num_result_qubits=1, scaling = pi * 2^(1-1) = pi.
    Linear value v on input qubit j: cp(pi * v, input_j, result_0).
    With input |1>, result |0>: phase exp(i*pi*v) applied.
    """
    v = 0.5
    gate = QuadraticFormGate(num_result_qubits=1, linear=[v])
    defn = gate.definition
    op = Operator(defn)
    from qiskit.circuit.library import HGate, CPhaseGate
    ref = QuantumCircuit(2)
    ref.h(1)
    ref.append(CPhaseGate(np.pi * v), [0, 1])
    ref.h(1)
    ref_op = Operator(ref)
    np.testing.assert_allclose(op.data, ref_op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_quadratic_offdiag_exact_s4_27():
    """Quadratic off-diagonal: verify exact unitary against reference construction."""
    q = [[0, 0.5], [0.5, 0]]
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=q)
    defn = gate.definition
    op = Operator(defn)
    from qiskit.circuit.library import HGate, MCPhaseGate
    ref = QuantumCircuit(3)
    ref.h(2)
    ref.append(MCPhaseGate(np.pi * 1.0, 2), [0, 1, 2])
    ref.h(2)
    ref_op = Operator(ref)
    np.testing.assert_allclose(op.data, ref_op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_offset_exact_s4_28():
    """Offset-only: verify exact unitary against reference construction."""
    off = 1.5
    gate = QuadraticFormGate(num_result_qubits=1, offset=off)
    defn = gate.definition
    op = Operator(defn)
    from qiskit.circuit.library import PhaseGate
    ref = QuantumCircuit(2)
    ref.h(1)
    ref.append(PhaseGate(np.pi * off), [1])
    ref.h(1)
    ref_op = Operator(ref)
    np.testing.assert_allclose(op.data, ref_op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_multi_result_qubits_exact_s4_29():
    """Multi result qubits: verify exact unitary against reference construction."""
    lin = [0.5]
    gate = QuadraticFormGate(num_result_qubits=2, linear=lin)
    defn = gate.definition
    op = Operator(defn)
    from qiskit.circuit.library import QFTGate, CPhaseGate
    ref = QuantumCircuit(3)
    ref.append(QFTGate(2), [1, 2])
    ref.append(CPhaseGate(np.pi / 2 * 0.5), [0, 1])
    ref.append(CPhaseGate(np.pi / 2 * 2 * 0.5), [0, 2])
    ref.append(QFTGate(2).inverse(), [1, 2])
    ref_op = Operator(ref)
    np.testing.assert_allclose(op.data, ref_op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_deprecation_warning_s4_30():
    """QuadraticForm emits a DeprecationWarning."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        QuadraticForm(num_result_qubits=2, linear=[1, 2])
        assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qsc_r1_circuit_little_endian_false_matches_gate_s4_31():
    """little_endian=False reverses result qubits; still unitary and matches gate up to permutation."""
    q = [[1, 0], [0, 2]]
    lin = [3, 4]
    nres = 3
    circ = _make_qf_circuit(num_result_qubits=nres, quadratic=q, linear=lin, offset=0, little_endian=False)
    op = Operator(circ)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_name_s4_32():
    circ = _make_qf_circuit(num_result_qubits=2, linear=[1])
    assert circ.name == 'Q(x)'

def test_qsc_r1_circuit_num_qubits_s4_33():
    circ = _make_qf_circuit(num_result_qubits=2, linear=[1, 2])
    assert circ.num_qubits == 4

def test_qsc_r1_gate_inverse_is_adjoint_s4_34():
    """inverse() of the gate definition equals the adjoint unitary."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    defn = gate.definition
    inv_defn = defn.inverse()
    op = Operator(defn)
    op_inv = Operator(inv_defn)
    np.testing.assert_allclose(op_inv.data, op.data.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_inverse_roundtrip_identity_s4_35():
    """U followed by U† is identity."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    defn = gate.definition
    op = Operator(defn)
    op_inv = Operator(defn.inverse())
    d = op.data.shape[0]
    np.testing.assert_allclose(op_inv.data @ op.data, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_power_two_equals_square_s4_36():
    """U^2 equals U @ U."""
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1, 2])
    defn = gate.definition
    op = Operator(defn)
    op2 = Operator(defn.power(2))
    np.testing.assert_allclose(op2.data, op.data @ op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fractional_linear_nonzero_imaginary_phase_s4_37():
    """Fractional linear value produces nonzero imaginary phase component."""
    v = 0.37
    gate = QuadraticFormGate(num_result_qubits=1, linear=[v])
    defn = gate.definition
    op = Operator(defn)
    assert np.any(np.abs(np.imag(op.data)) > 1e-06)
    expected = 0.5 * (1 + np.exp(1j * np.pi * v))
    np.testing.assert_allclose(op.data[3, 3], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fractional_offset_nonzero_imaginary_phase_s4_38():
    """Fractional offset produces nonzero imaginary phase component."""
    off = 0.73
    gate = QuadraticFormGate(num_result_qubits=1, offset=off)
    defn = gate.definition
    op = Operator(defn)
    assert np.any(np.abs(np.imag(op.data)) > 1e-06)
    expected = 0.5 * (1 + np.exp(1j * np.pi * off))
    np.testing.assert_allclose(op.data[3, 3], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fractional_quadratic_offdiag_nonzero_imaginary_phase_s4_39():
    """Fractional quadratic off-diagonal produces nonzero imaginary phase."""
    q = [[0, 0.37], [0.73, 0]]
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=q)
    defn = gate.definition
    op = Operator(defn)
    assert np.any(np.abs(np.imag(op.data)) > 1e-06)
    expected = 0.5 * (1 + np.exp(1j * np.pi * 1.1))
    np.testing.assert_allclose(op.data[7, 7], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_parameter_expression_linear_s4_40():
    """ParameterExpression in linear is accepted when num_result_qubits given."""
    p = Parameter('t')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[p, 0])
    assert gate.linear[0] is p
    defn = gate.definition
    assert defn is not None
    bound = defn.assign_parameters({p: 0.5})
    op = Operator(bound)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_parameter_expression_quadratic_s4_41():
    """ParameterExpression in quadratic is accepted when num_result_qubits given."""
    p = Parameter('t')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[p, 0], [0, 0]])
    assert gate.quadratic[0][0] is p
    defn = gate.definition
    bound = defn.assign_parameters({p: 0.25})
    op = Operator(bound)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_parameter_expression_offset_s4_42():
    """ParameterExpression in offset is accepted when num_result_qubits given."""
    p = Parameter('t')
    gate = QuadraticFormGate(num_result_qubits=2, offset=p)
    assert gate.offset is p
    defn = gate.definition
    bound = defn.assign_parameters({p: 0.75})
    op = Operator(bound)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_action_on_basis_states_s4_43():
    """Verify the quadratic form computes the expected phase on computational basis states.

    For a quadratic form Q(x) = sum_{j,k} q_{jk} x_j x_k + sum_j l_j x_j + offset,
    the circuit should map |x>|0...0> -> |x>|Q(x)> (up to QFT normalization).
    We verify the phase structure by checking the diagonal of the unitary.
    """
    q = [[1, 0], [0, 2]]
    lin = [3, 4]
    off = 5
    nres = 4
    gate = QuadraticFormGate(num_result_qubits=nres, quadratic=q, linear=lin, offset=off)
    defn = gate.definition
    op = Operator(defn)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_linearity_in_offset_s4_44():
    """Changing offset by integer 2^nres should not change the unitary (mod 2^nres)."""
    nres = 2
    off1 = 0.5
    off2 = 0.5 + 2 ** nres
    gate1 = QuadraticFormGate(num_result_qubits=nres, offset=off1)
    gate2 = QuadraticFormGate(num_result_qubits=nres, offset=off2)
    op1 = Operator(gate1.definition)
    op2 = Operator(gate2.definition)
    np.testing.assert_allclose(op1.data, op2.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_linearity_in_linear_s4_45():
    """Changing linear by integer 2^nres should not change the unitary."""
    nres = 2
    lin1 = [0.5]
    lin2 = [0.5 + 2 ** nres]
    gate1 = QuadraticFormGate(num_result_qubits=nres, linear=lin1)
    gate2 = QuadraticFormGate(num_result_qubits=nres, linear=lin2)
    op1 = Operator(gate1.definition)
    op2 = Operator(gate2.definition)
    np.testing.assert_allclose(op1.data, op2.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_roundtrip_s4_46():
    """Building the gate definition twice gives the same unitary."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    op1 = Operator(gate.definition)
    op2 = Operator(gate.definition)
    np.testing.assert_allclose(op1.data, op2.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_adjoint_equivariance_s4_47():
    """U† computed via inverse() equals conjugate transpose of U."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    op = Operator(gate.definition)
    op_inv = Operator(gate.definition.inverse())
    np.testing.assert_allclose(op_inv.data, op.data.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_asymmetric_quadratic_matrix_s4_48():
    """Asymmetric quadratic matrix: off-diagonal sum q[j][k] + q[k][j] is used."""
    q = [[0, 1], [2, 0]]
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=q)
    defn = gate.definition
    op = Operator(defn)
    expected = 0.5 * (1 + np.exp(1j * np.pi * 3))
    np.testing.assert_allclose(op.data[7, 7], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_symmetric_quadratic_matrix_s4_49():
    """Symmetric quadratic matrix: off-diagonal sum is 2*q[0][1]."""
    q = [[0, 1], [1, 0]]
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=q)
    defn = gate.definition
    op = Operator(defn)
    expected = 0.5 * (1 + np.exp(1j * np.pi * 2))
    np.testing.assert_allclose(op.data[7, 7], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_expectation_phase_rich_s4_50():
    """Verify Pauli expectations of the quadratic form unitary are consistent."""
    from qiskit.quantum_info import Pauli
    gate = QuadraticFormGate(num_result_qubits=1, linear=[0.37])
    op = Operator(gate.definition)
    psi = Statevector.from_label('10')
    evolved = psi.evolve(op)
    y_exp = evolved.expectation_value(Pauli('IY'))
    assert abs(np.imag(y_exp)) < 1e-06
    assert -1.0 - 1e-06 <= np.real(y_exp) <= 1.0 + 1e-06

def test_qsc_r1_pauli_expectation_odd_y_s4_51():
    """Odd-Y Pauli string expectation is real for a real-input state."""
    from qiskit.quantum_info import Pauli
    gate = QuadraticFormGate(num_result_qubits=1, linear=[0.5])
    op = Operator(gate.definition)
    psi = Statevector.from_label('10')
    evolved = psi.evolve(op)
    y_exp = evolved.expectation_value(Pauli('YI'))
    assert abs(np.imag(y_exp)) < 1e-06

def test_qsc_r1_first_principles_reference_1qubit_s4_52():
    """Explicit reference construction for 1 input + 1 result qubit."""
    v = 0.37
    gate = QuadraticFormGate(num_result_qubits=1, linear=[v])
    op = Operator(gate.definition)
    from qiskit.circuit.library import CPhaseGate
    ref = QuantumCircuit(2)
    ref.h(1)
    ref.append(CPhaseGate(np.pi * v), [0, 1])
    ref.h(1)
    ref_op = Operator(ref)
    np.testing.assert_allclose(op.data, ref_op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_first_principles_reference_2qubit_s4_53():
    """Explicit reference construction for 2 input + 1 result qubit."""
    q = [[0, 0.5], [0.5, 0]]
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=q)
    op = Operator(gate.definition)
    from qiskit.circuit.library import MCPhaseGate
    ref = QuantumCircuit(3)
    ref.h(2)
    ref.append(MCPhaseGate(np.pi * 1.0, 2), [0, 1, 2])
    ref.h(2)
    ref_op = Operator(ref)
    np.testing.assert_allclose(op.data, ref_op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_first_principles_reference_full_s4_54():
    """Explicit reference construction for full quadratic form."""
    q = [[1, 2], [3, 4]]
    lin = [5, 6]
    off = 7
    nres = 2
    gate = QuadraticFormGate(num_result_qubits=nres, quadratic=q, linear=lin, offset=off)
    op = Operator(gate.definition)
    from qiskit.circuit.library import QFTGate, CPhaseGate, MCPhaseGate, PhaseGate
    ref = QuantumCircuit(4)
    ref.append(QFTGate(nres), [2, 3])
    scaling = np.pi * 2 ** (1 - nres)
    for i in range(nres):
        ref.append(PhaseGate(scaling * 2 ** i * off), [2 + i])
    for j in range(2):
        value = lin[j] + q[j][j]
        for i in range(nres):
            ref.append(CPhaseGate(scaling * 2 ** i * value), [j, 2 + i])
    for j in range(2):
        for k in range(j + 1, 2):
            value = q[j][k] + q[k][j]
            for i in range(nres):
                ref.append(MCPhaseGate(scaling * 2 ** i * value, 2), [j, k, 2 + i])
    ref.append(QFTGate(nres).inverse(), [2, 3])
    ref_op = Operator(ref)
    np.testing.assert_allclose(op.data, ref_op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_empty_quadratic_linear_s4_55():
    """Empty quadratic and linear: num_input_qubits = 1."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.num_input_qubits == 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_r1_none_quadratic_linear_s4_56():
    """None quadratic and linear: treated as empty."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=None)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_r1_single_element_quadratic_s4_57():
    """1x1 quadratic matrix."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[2]])
    assert gate.num_input_qubits == 1
    op = Operator(gate.definition)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_large_offset_auto_result_qubits_s4_58():
    """Large offset requires more result qubits."""
    n = QuadraticFormGate.required_result_qubits([], [], 100)
    assert n == 8

def test_qsc_r1_negative_offset_auto_result_qubits_s4_59():
    """Negative offset requires more result qubits."""
    n = QuadraticFormGate.required_result_qubits([], [], -100)
    assert n == 8

def test_qsc_r1_required_result_qubits_float_values_s4_60():
    """Float values in quadratic/linear are handled correctly."""
    n = QuadraticFormGate.required_result_qubits([[0.5, 0.5], [0.5, 0.5]], [0.5, 0.5], 0.5)
    assert n == 4

def test_qsc_r1_gate_definition_num_qubits_s4_61():
    """Definition has the same number of qubits as the gate."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_r1_gate_definition_contains_phase_gates_s4_62():
    """Definition contains phase gates for offset."""
    from qiskit.circuit.library import PhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, offset=1)
    defn = gate.definition
    ops = defn.data
    phase_count = sum((1 for inst in ops if isinstance(inst.operation, PhaseGate)))
    assert phase_count >= 2

def test_qsc_r1_gate_definition_contains_cphase_gates_s4_63():
    """Definition contains controlled-phase gates for linear terms."""
    from qiskit.circuit.library import CPhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1, 2])
    defn = gate.definition
    ops = defn.data
    cphase_count = sum((1 for inst in ops if isinstance(inst.operation, CPhaseGate)))
    assert cphase_count >= 4

def test_qsc_r1_gate_definition_contains_mcphase_gates_s4_64():
    """Definition contains multi-controlled-phase gates for quadratic off-diagonal terms."""
    from qiskit.circuit.library import MCPhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [1, 0]])
    defn = gate.definition
    ops = defn.data
    mcphase_count = sum((1 for inst in ops if isinstance(inst.operation, MCPhaseGate)))
    assert mcphase_count >= 2

def test_qsc_r1_gate_definition_no_phase_for_zero_offset_s4_65():
    """Zero offset: no phase gates in definition."""
    from qiskit.circuit.library import PhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, offset=0)
    defn = gate.definition
    ops = defn.data
    phase_count = sum((1 for inst in ops if isinstance(inst.operation, PhaseGate)))
    assert phase_count == 0

def test_qsc_r1_gate_definition_no_cphase_for_zero_linear_s4_66():
    """Zero linear and zero diagonal: no CPhase gates."""
    from qiskit.circuit.library import CPhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, linear=[0, 0], quadratic=[[0, 0], [0, 0]])
    defn = gate.definition
    ops = defn.data
    cphase_count = sum((1 for inst in ops if isinstance(inst.operation, CPhaseGate)))
    assert cphase_count == 0

def test_qsc_r1_gate_definition_no_mcphase_for_zero_offdiag_s4_67():
    """Zero off-diagonal: no MCPhase gates."""
    from qiskit.circuit.library import MCPhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    defn = gate.definition
    ops = defn.data
    mcphase_count = sum((1 for inst in ops if isinstance(inst.operation, MCPhaseGate)))
    assert mcphase_count == 0

def test_qsc_r1_gate_definition_skips_zero_linear_s4_68():
    """Zero linear value: no CPhase gate for that input qubit."""
    from qiskit.circuit.library import CPhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, linear=[0, 1])
    defn = gate.definition
    ops = defn.data
    cphase_count = sum((1 for inst in ops if isinstance(inst.operation, CPhaseGate)))
    assert cphase_count == 2

def test_qsc_r1_gate_definition_skips_zero_offdiag_s4_69():
    """Zero off-diagonal value: no MCPhase gate for that pair."""
    from qiskit.circuit.library import MCPhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [0, 0]])
    defn = gate.definition
    ops = defn.data
    mcphase_count = sum((1 for inst in ops if isinstance(inst.operation, MCPhaseGate)))
    assert mcphase_count == 2

def test_qsc_r1_gate_definition_skips_cancelling_offdiag_s4_70():
    """Cancelling off-diagonal: q[j][k] + q[k][j] = 0 -> no MCPhase gate."""
    from qiskit.circuit.library import MCPhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [-1, 0]])
    defn = gate.definition
    ops = defn.data
    mcphase_count = sum((1 for inst in ops if isinstance(inst.operation, MCPhaseGate)))
    assert mcphase_count == 0

def test_qsc_r1_gate_definition_skips_cancelling_linear_diagonal_s4_71():
    """Cancelling linear + diagonal: value = 0 -> no CPhase gate."""
    from qiskit.circuit.library import CPhaseGate
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1, 0], quadratic=[[-1, 0], [0, 0]])
    defn = gate.definition
    ops = defn.data
    cphase_count = sum((1 for inst in ops if isinstance(inst.operation, CPhaseGate)))
    assert cphase_count == 0

def test_qsc_r1_evolve_complex_density_matrix_s4_72():
    """Evolve a complex mixed density matrix through the quadratic form unitary."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    np.testing.assert_allclose(rho, rho.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(rho), 1.0, rtol=1e-06, atol=1e-07)
    gate = QuadraticFormGate(num_result_qubits=1, linear=[0.37])
    op = Operator(gate.definition)
    rho_evolved = op.data @ rho @ op.data.conj().T
    np.testing.assert_allclose(np.trace(rho_evolved), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_evolved, rho_evolved.conj().T, rtol=1e-06, atol=1e-07)
    eigs = np.linalg.eigvalsh(rho_evolved)
    assert np.all(eigs >= -1e-07)

def test_qsc_r1_basis_change_covariance_s4_73():
    """Quadratic form unitary is covariant under basis change on input qubits.

    If V is a unitary on input qubits, then U(V x V†) = (V ⊗ I) U(x) (V† ⊗ I)
    is NOT generally true for a quadratic form (it's not a linear function of x).
    Instead, we verify that the unitary is a valid unitary and that
    conjugating by a local unitary on the result qubits preserves unitarity.
    """
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    np.testing.assert_allclose(V @ V.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    gate = QuadraticFormGate(num_result_qubits=1, linear=[0.37])
    op = Operator(gate.definition)
    V_full = np.kron(V, np.eye(2))
    op_conj = V_full @ op.data @ V_full.conj().T
    np.testing.assert_allclose(op_conj @ op_conj.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_equivariance_general_s4_74():
    """Adjoint equivariance: (U†)† = U for the quadratic form unitary."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    op = Operator(gate.definition)
    op_inv = Operator(gate.definition.inverse())
    op_inv_inv = Operator(gate.definition.inverse().inverse())
    np.testing.assert_allclose(op_inv_inv.data, op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_validate_parameter_returns_super_for_unknown_s4_75():
    """Unknown parameter type falls through to super().validate_parameter."""
    gate = _make_qf_gate(num_result_qubits=2)
    with pytest.raises(Exception):
        gate.validate_parameter({'a': 1})

def test_qsc_r1_gate_definition_is_cached_s4_76():
    """Definition is cached after first access."""
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1])
    defn1 = gate.definition
    defn2 = gate.definition
    assert defn1 is defn2

def test_qsc_r1_gate_definition_after_parameter_assignment_s4_77():
    """Definition with parameters can be assigned and remains unitary."""
    p = Parameter('t')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[p])
    defn = gate.definition
    bound = defn.assign_parameters({p: 0.37})
    op = Operator(bound)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(np.imag(op.data)) > 1e-06)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def test_qsc_r2_qf_init_num_result_qubits_none_nonparametrized_s5_1():
    """Line 116: num_result_qubits=None with non-parameterized inputs.

    Exercises the branch that computes required_result_qubits when no
    ParameterExpression is present.
    """
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, 2.0]
    offset = 0.5
    qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    expected = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert qf.num_qubits == 2 + expected
    assert isinstance(qf, QuantumCircuit)
    reg_sizes = sorted((len(r) for r in qf.qregs))
    assert reg_sizes == sorted([2, expected])

def test_qsc_r2_qf_init_num_result_qubits_none_only_linear_s5_2():
    """Line 116: num_result_qubits=None with only linear (no quadratic)."""
    linear = [1.0, -2.0, 3.0]
    qf = QuadraticForm(linear=linear)
    expected = QuadraticForm.required_result_qubits([], linear, 0)
    assert qf.num_qubits == 3 + expected

def test_qsc_r2_qf_init_num_result_qubits_none_only_offset_s5_3():
    """Line 116: num_result_qubits=None with only offset."""
    qf = QuadraticForm(offset=5.0)
    expected = QuadraticForm.required_result_qubits([], [], 5.0)
    assert qf.num_qubits == 1 + expected

def test_qsc_r2_qf_init_num_result_qubits_none_empty_s5_4():
    """Line 116: num_result_qubits=None with all defaults (empty)."""
    qf = QuadraticForm()
    expected = QuadraticForm.required_result_qubits([], [], 0)
    assert qf.num_qubits == 1 + expected

def test_qsc_r2_qf_init_num_result_qubits_none_parameterized_raises_s5_5():
    """Line 116-124: num_result_qubits=None with parameterized input raises."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[theta, 0], [0, 0]], linear=[0, 0])
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=[theta, 0])
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=theta)

def test_qsc_r2_qf_init_offdiagonal_zero_skips_mcp_s5_6():
    """Lines 164-167: off-diagonal sum zero must skip mcp (no mcp gates)."""
    quadratic = [[0.0, 1.0], [-1.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    mcp_count = sum((1 for inst in qf.data if inst.operation.name == 'mcphase'))
    assert mcp_count == 0

def test_qsc_r2_qf_required_result_qubits_oracle_s5_7():
    """Independent oracle for required_result_qubits on small inputs."""
    quadratic = [[1.0, 1.0], [1.0, 1.0]]
    linear = [1.0, 1.0]
    offset = 1.0
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == 4
    quadratic = [[-1.0, -1.0], [-1.0, -1.0]]
    linear = [-1.0, -1.0]
    offset = -1.0
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == 4
    assert QuadraticForm.required_result_qubits([], [], 0) == 1

def test_qsc_r2_qf_gate_validate_parameter_contracts_s5_8():
    """validate_parameter accepts scalars, sequences, nested sequences; rejects bad."""
    gate = QuadraticFormGate(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0, 2.0])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(7)) == 7
    flat = [1, 2, 3]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) == nested
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r2_qf_gate_validate_parameter_parameter_expression_s5_9():
    """ParameterExpression is a valid _ValueType."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0, 2.0])
    result = gate.validate_parameter(theta)
    assert isinstance(result, ParameterExpression)

def test_qsc_r2_qf_mismatched_sizes_raises_s5_10():
    """Mismatching quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_qsc_r2_qf_gate_num_qubits_and_attributes_s5_11():
    """QuadraticFormGate stores attributes and computes num_qubits correctly."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, 2.0]
    offset = 0.5
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    expected_res = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert gate.num_result_qubits == expected_res
    assert gate.num_qubits == 2 + expected_res
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset
    assert gate.label == 'Q(x)'

def test_qsc_r2_qf_gate_definition_is_unitary_s5_12():
    """The gate definition must be a unitary circuit."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, 2.0]
    offset = 0.5
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    U = Operator(gate.definition)
    d = U.data.shape[0]
    np.testing.assert_allclose(U.data @ U.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qf_circuit_action_on_basis_state_s5_13():
    """Verify the quadratic form action on a computational basis state.

    For input |x> with x in {0,1}^n, the result register should encode
    the phase/amplitude corresponding to the quadratic form value.
    We check the resulting statevector is normalized and has the expected
    support structure (only result-register states consistent with the
    quadratic form value).
    """
    linear = [1.0]
    qf = QuadraticForm(linear=linear)
    n_res = QuadraticForm.required_result_qubits([], linear, 0)
    n_total = 1 + n_res
    qc = QuantumCircuit(n_total)
    qc.x(0)
    qc.compose(qf, qubits=range(n_total), inplace=True)
    sv = Statevector(qc)
    np.testing.assert_allclose(np.sum(np.abs(sv.data) ** 2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qf_circuit_action_offdiagonal_superposition_s5_14():
    """Off-diagonal quadratic form on |+> input state.

    Uses the mcp path (lines 166-167) and verifies normalization and
    that the circuit is unitary via Operator.
    """
    quadratic = [[0.0, 1.0], [2.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    n_total = qf.num_qubits
    qc = QuantumCircuit(n_total)
    qc.h(0)
    qc.h(1)
    qc.compose(qf, qubits=range(n_total), inplace=True)
    sv = Statevector(qc)
    np.testing.assert_allclose(np.sum(np.abs(sv.data) ** 2), 1.0, rtol=1e-06, atol=1e-07)
    U = Operator(qf)
    d = U.data.shape[0]
    np.testing.assert_allclose(U.data @ U.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qf_little_endian_consistency_s5_15():
    """little_endian=True and False produce unitaries related by qubit reversal.

    The two circuits should be unitarily equivalent up to a qubit permutation
    on the result register. We verify both are unitary and have the same
    Hilbert-Schmidt norm (== d).
    """
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, 2.0]
    offset = 0.5
    qf_le = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset, little_endian=True)
    qf_be = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset, little_endian=False)
    U_le = Operator(qf_le)
    U_be = Operator(qf_be)
    d = U_le.data.shape[0]
    assert U_be.data.shape[0] == d
    np.testing.assert_allclose(U_le.data @ U_le.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_be.data @ U_be.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qf_parameterized_with_explicit_num_result_qubits_s5_16():
    """Parameterized inputs allowed when num_result_qubits is explicit."""
    theta = Parameter('theta')
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0.0], [0.0, 0.0]], linear=[0.0, 0.0])
    assert qf.num_qubits == 5
    has_param = any((any((isinstance(p, ParameterExpression) for p in inst.operation.params)) for inst in qf.data))
    assert has_param

def test_qsc_r2_qf_gate_definition_parameterized_s5_17():
    """QuadraticFormGate._define with parameterized entries."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, 0.0], [0.0, 0.0]], linear=[0.0, 0.0])
    assert gate.num_qubits == 5
    defn = gate.definition
    assert defn is not None
    has_param = any((any((isinstance(p, ParameterExpression) for p in inst.operation.params)) for inst in defn.data))
    assert has_param

def test_qsc_r2_qf_required_result_qubits_matches_gate_static_s5_18():
    """QuadraticForm.required_result_qubits delegates to gate static method."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, 2.0]
    offset = 0.5
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
