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
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _qf_action(gate_or_circuit, x_bits, num_input_qubits, num_result_qubits):
    """Compute the Q(x) value encoded in the result register for a given input
    bitstring x (list of 0/1, little-endian input ordering).

    Returns the integer value read from the result register (little-endian).
    """
    qc = QuantumCircuit(num_input_qubits + num_result_qubits)
    for i, b in enumerate(x_bits):
        if b:
            qc.x(i)
    qc.compose(gate_or_circuit, qubits=range(num_input_qubits + num_result_qubits), inplace=True)
    sv = Statevector(qc)
    probs = sv.probabilities_dict()
    best = max(probs, key=probs.get)
    result_bits = best[:num_result_qubits][::-1]
    val = 0
    for i, b in enumerate(result_bits):
        if b == '1':
            val += 2 ** i
    return val

def _expected_qf(quadratic, linear, offset, x):
    """Reference quadratic form value: x^T Q x + l^T x + offset."""
    n = len(x)
    val = float(offset)
    for j in range(n):
        val += linear[j] * x[j]
        for k in range(n):
            val += quadratic[j][k] * x[j] * x[k]
    return val

def test_qsc_noobs_r1_required_result_qubits_exact_values_s4_1():
    quadratic = [[1.0, 2.0], [3.0, -1.0]]
    linear = [2.0, -3.0]
    offset = 1.5
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == 5
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == 5

def test_qsc_noobs_r1_required_result_qubits_negative_only_s4_2():
    quadratic = [[-1.0, -2.0], [-3.0, -4.0]]
    linear = [-1.0, -1.0]
    offset = -1.0
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == 5

def test_qsc_noobs_r1_validate_parameter_scalar_and_sequence_s4_3():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0, 1.0], offset=0.0)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(7)) == 7
    seq = [1, 2.0, np.float64(3.0)]
    assert gate.validate_parameter(seq) is seq
    nested = [[1, 2], [3.0, 4.0]]
    assert gate.validate_parameter(nested) is nested

def test_qsc_noobs_r1_validate_parameter_invalid_raises_s4_4():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0, 1.0], offset=0.0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_qsc_noobs_r1_gate_attributes_and_num_qubits_s4_5():
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [5.0, 6.0]
    offset = 7.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    expected_res = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert gate.num_result_qubits == expected_res
    assert gate.num_qubits == 2 + expected_res
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'Q(x)'

def test_qsc_noobs_r1_gate_mismatched_sizes_raises_s4_6():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_noobs_r1_gate_defaults_s4_7():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_noobs_r1_gate_define_returns_none_and_sets_definition_s4_8():
    gate = QuadraticFormGate(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0, 1.0], offset=0.0)
    assert gate._define() is None
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_noobs_r1_gate_definition_contains_qft_and_inverse_s4_9():
    gate = QuadraticFormGate(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0, 1.0], offset=0.0)
    _ = gate.definition
    names = [inst.operation.name for inst in gate.definition.data]
    assert any(('qft' in n for n in names))

def test_qsc_noobs_r1_gate_action_linear_only_s4_10():
    quadratic = [[0.0, 0.0], [0.0, 0.0]]
    linear = [1.0, 2.0]
    offset = 0.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    for x in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        got = _qf_action(gate, list(x), n_in, n_res)
        expected = _expected_qf(quadratic, linear, offset, list(x))
        assert got == int(round(expected)), f'x={x}: got {got}, expected {expected}'

def test_qsc_noobs_r1_gate_action_quadratic_only_s4_11():
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    for x in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        got = _qf_action(gate, list(x), n_in, n_res)
        expected = _expected_qf(quadratic, linear, offset, list(x))
        assert got == int(round(expected)), f'x={x}: got {got}, expected {expected}'

def test_qsc_noobs_r1_gate_action_full_form_s4_12():
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [5.0, 6.0]
    offset = 7.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    for x in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        got = _qf_action(gate, list(x), n_in, n_res)
        expected = _expected_qf(quadratic, linear, offset, list(x))
        assert got == int(round(expected)), f'x={x}: got {got}, expected {expected}'

def test_qsc_noobs_r1_gate_action_negative_values_s4_13():
    quadratic = [[-1.0, 0.0], [0.0, -1.0]]
    linear = [-1.0, -1.0]
    offset = -1.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    modulus = 2 ** n_res
    for x in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        got = _qf_action(gate, list(x), n_in, n_res)
        expected = _expected_qf(quadratic, linear, offset, list(x))
        assert got == int(round(expected)) % modulus, f'x={x}: got {got}, expected {expected}'

def test_qsc_noobs_r1_quadratic_form_matches_gate_action_s4_14():
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [5.0, 6.0]
    offset = 7.0
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    assert qf.num_qubits == n_in + n_res
    for x in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        got_qf = _qf_action(qf, list(x), n_in, n_res)
        got_gate = _qf_action(gate, list(x), n_in, n_res)
        assert got_qf == got_gate, f'x={x}: qf {got_qf}, gate {got_gate}'

def test_qsc_noobs_r1_quadratic_form_mismatched_sizes_raises_s4_15():
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_noobs_r1_quadratic_form_parameterized_requires_num_result_qubits_s4_16():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[1.0, 1.0])

def test_qsc_noobs_r1_quadratic_form_parameterized_with_num_result_qubits_s4_17():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[1.0, 1.0])
    assert qf.num_qubits == 2 + 3

def test_qsc_noobs_r1_little_endian_flag_changes_circuit_s4_18():
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0, 1.0]
    offset = 0.0
    with pytest.warns(DeprecationWarning):
        qf_le = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset, little_endian=True)
    with pytest.warns(DeprecationWarning):
        qf_be = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset, little_endian=False)
    assert qf_le.num_qubits == qf_be.num_qubits
    op_le = Operator(qf_le)
    op_be = Operator(qf_be)
    assert not np.allclose(op_le.data, op_be.data)

def test_qsc_noobs_r1_gate_is_unitary_s4_19():
    gate = QuadraticFormGate(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[5.0, 6.0], offset=7.0)
    op = Operator(gate)
    d = op.data.shape[0]
    ident = np.eye(d, dtype=complex)
    np.testing.assert_allclose(op.data @ op.data.conj().T, ident, atol=1e-08)
    np.testing.assert_allclose(op.data.conj().T @ op.data, ident, atol=1e-08)

def test_qsc_noobs_r1_gate_adjoint_roundtrip_s4_20():
    gate = QuadraticFormGate(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[5.0, 6.0], offset=7.0)
    op = Operator(gate)
    adj = op.adjoint()
    prod = adj.data @ op.data
    d = prod.shape[0]
    np.testing.assert_allclose(prod, np.eye(d, dtype=complex), atol=1e-08)

def test_qsc_noobs_r1_gate_action_on_superposition_input_s4_21():
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0, 1.0]
    offset = 0.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    qc.h(0)
    qc.p(np.pi / 3, 0)
    qc.h(1)
    qc.p(np.pi / 5, 1)
    qc.compose(gate, qubits=range(n_in + n_res), inplace=True)
    sv = Statevector(qc)
    ref = np.zeros(2 ** (n_in + n_res), dtype=complex)
    amp = np.zeros(2 ** n_in, dtype=complex)
    amp[0] = 1.0 / 2.0
    amp[1] = np.exp(1j * np.pi / 3) / 2.0
    amp[2] = np.exp(1j * np.pi / 5) / 2.0
    amp[3] = np.exp(1j * (np.pi / 3 + np.pi / 5)) / 2.0
    for x in range(2 ** n_in):
        bits = [x >> i & 1 for i in range(n_in)]
        val = int(round(_expected_qf(quadratic, linear, offset, bits))) % 2 ** n_res
        idx = x | val << n_in
        ref[idx] += amp[x]
    np.testing.assert_allclose(sv.data, ref, atol=1e-08)

def test_qsc_noobs_r1_offset_only_s4_22():
    gate = QuadraticFormGate(quadratic=[[0.0]], linear=[0.0], offset=3.0)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    for x in [(0,), (1,)]:
        got = _qf_action(gate, list(x), n_in, n_res)
        expected = _expected_qf([[0.0]], [0.0], 3.0, list(x))
        assert got == int(round(expected)) % 2 ** n_res

def test_qsc_noobs_r1_three_qubit_quadratic_form_s4_23():
    quadratic = [[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [1.0, 0.0, 1.0]]
    linear = [1.0, 2.0, 3.0]
    offset = 1.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    assert n_in == 3
    for x in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]:
        got = _qf_action(gate, list(x), n_in, n_res)
        expected = _expected_qf(quadratic, linear, offset, list(x))
        assert got == int(round(expected)) % 2 ** n_res, f'x={x}: got {got}, expected {expected}'

def test_qsc_noobs_r1_definition_no_extra_gates_when_zero_s4_24():
    gate = QuadraticFormGate(quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    defn = gate.definition
    names = [inst.operation.name for inst in defn.data]
    assert 'p' not in names
    assert 'cp' not in names
    assert 'mcp' not in names

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def test_qsc_noobs_r1_required_result_qubits_zero_case_s5_1():
    assert QuadraticFormGate.required_result_qubits([[0.0]], [0.0], 0.0) == 1

def test_qsc_noobs_r1_gate_assign_parameters_changes_operator_s5_2():
    theta = Parameter('theta')
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[1.0, 1.0])
    bound0 = qf.assign_parameters({theta: 0.0})
    bound1 = qf.assign_parameters({theta: 1.0})
    op0 = Operator(bound0)
    op1 = Operator(bound1)
    assert not np.allclose(op0.data, op1.data)

def test_qsc_noobs_r1_definition_has_expected_gate_types_s5_3():
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [5.0, 6.0]
    offset = 7.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    defn = gate.definition
    names = [inst.operation.name for inst in defn.data]
    assert 'p' in names
    assert 'cp' in names
    assert any(('qft' in n for n in names))

# === Segment 6 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _qf_action_s6(gate: QuadraticFormGate, x_bits: list[int]) -> np.ndarray:
    """Return the result-register statevector for a computational input |x>."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(x_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    sv = Statevector(qc)
    return np.asarray(sv.data).reshape(2 ** n_in, 2 ** n_res)

def test_qsc_noobs_r2_quadratic_form_param_quadratic_raises_s6_1():
    """Line 116: parameterized quadratic with num_result_qubits=None must raise."""
    a = Parameter('a')
    quadratic = [[a, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, quadratic=quadratic)

def test_qsc_noobs_r2_quadratic_form_param_linear_raises_s6_2():
    """Line 116: parameterized linear with num_result_qubits=None must raise."""
    b = Parameter('b')
    linear = [b, 1.0]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, linear=linear)

def test_qsc_noobs_r2_quadratic_form_param_offset_raises_s6_3():
    """Line 116: parameterized offset with num_result_qubits=None must raise."""
    c = Parameter('c')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(num_result_qubits=None, offset=c)

def test_qsc_noobs_r2_quadratic_form_param_quadratic_nested_raises_s6_4():
    """Line 116: parameterized entry deep in quadratic matrix triggers the check."""
    p = Parameter('p')
    quadratic = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, p]]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=quadratic)

def test_qsc_noobs_r2_quadratic_form_param_with_explicit_result_qubits_ok_s6_5():
    """When num_result_qubits is given, parameterized inputs are allowed."""
    a = Parameter('a')
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[a, 0.0], [0.0, 1.0]])
    assert a in qf.parameters
    assert qf.num_qubits == 5

def test_qsc_noobs_r2_qf_gate_required_result_qubits_boundary_s6_6():
    """required_result_qubits matches explicit formula for mixed-sign inputs."""
    quadratic = [[1.0, -2.0], [3.0, 4.0]]
    linear = [-1.0, 2.0]
    offset = -0.5
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    bounds = []
    for cond in (lambda v: v < 0, lambda v: v > 0):
        b = 0.0
        b += sum((sum((q for q in row if cond(q))) for row in quadratic))
        b += sum((l for l in linear if cond(l)))
        b += offset if cond(offset) else 0
        bounds.append(b)
    import math
    n_min = math.ceil(math.log2(max(-bounds[0], 1)))
    n_max = math.ceil(math.log2(bounds[1] + 1))
    expected = 1 + max(n_min, n_max)
    assert n == expected

def test_qsc_noobs_r2_qf_gate_validate_parameter_contracts_s6_7():
    """validate_parameter accepts scalars/sequences, rejects nested bad types."""
    gate = QuadraticFormGate(linear=[1.0, 2.0])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    flat = [1, 2.0, 3]
    assert gate.validate_parameter(flat) is flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_noobs_r2_qf_gate_mismatched_sizes_raises_s6_8():
    """Mismatched quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_noobs_r2_qf_gate_adjoint_roundtrip_s6_9():
    """Gate followed by its inverse returns the original state."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [0.5, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    n = gate.num_qubits
    qc = QuantumCircuit(n)
    for i in range(gate.num_input_qubits):
        qc.h(i)
        qc.s(i)
    qc.append(gate, range(n))
    qc.append(gate.inverse(), range(n))
    sv = Statevector(qc)
    ref = QuantumCircuit(n)
    for i in range(gate.num_input_qubits):
        ref.h(i)
        ref.s(i)
    ref_sv = Statevector(ref)
    np.testing.assert_allclose(sv.data, ref_sv.data, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _qf_action_s7(gate: QuadraticFormGate, x_bits: list[int]) -> np.ndarray:
    """Return the result-register statevector for a computational input |x>.

    Qiskit is little-endian: qubit 0 is the least significant bit.  The input
    register occupies qubits [0, n_in) and the result register occupies qubits
    [n_in, n_in + n_res).  Hence the flat statevector index is
    ``x + k * 2**n_in`` where ``x`` is the integer encoded by ``x_bits`` and
    ``k`` is the integer encoded by the result register.
    """
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(x_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    sv = np.asarray(Statevector(qc).data)
    x_int = sum((int(b) << i for i, b in enumerate(x_bits)))
    return sv[x_int::2 ** n_in]

def test_qsc_noobs_r2_qf_gate_linear_phase_oracle_s7_1():
    """Linear form: result register encodes the integer value f(x) mod 2^n_res."""
    linear = [1.0, 2.0]
    gate = QuadraticFormGate(linear=linear)
    n_res = gate.num_result_qubits
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        amps = _qf_action_s7(gate, x)
        nz = np.flatnonzero(np.abs(amps) > 1e-09)
        assert nz.size == 1
        k = int(nz[0])
        f_val = linear[0] * x[0] + linear[1] * x[1]
        expected_k = int(round(f_val)) % 2 ** n_res
        assert k == expected_k
        np.testing.assert_allclose(amps[k], 1.0 + 0j, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qf_gate_superposition_input_s7_2():
    """Apply gate to |+>|+> input and check against explicit value-encoding sum."""
    quadratic = [[0.0, 1.0], [1.0, 0.0]]
    linear = [1.0, 0.0]
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i in range(n_in):
        qc.h(i)
    qc.append(gate, range(n_in + n_res))
    sv = np.asarray(Statevector(qc).data)
    ref = np.zeros_like(sv)
    for x0 in (0, 1):
        for x1 in (0, 1):
            x = [x0, x1]
            f_val = sum((linear[i] * x[i] for i in range(2)))
            for i in range(2):
                for j in range(2):
                    f_val += quadratic[i][j] * x[i] * x[j]
            k = int(round(f_val)) % 2 ** n_res
            x_int = x0 + 2 * x1
            ref[x_int + k * 2 ** n_in] += 0.5
    np.testing.assert_allclose(sv, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qf_gate_zero_form_identity_like_s7_3():
    """Zero quadratic/linear/offset yields a gate whose action is identity on input."""
    gate = QuadraticFormGate(quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    n_res = gate.num_result_qubits
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        amps = _qf_action_s7(gate, x)
        nz = np.flatnonzero(np.abs(amps) > 1e-09)
        assert nz.size == 1
        assert int(nz[0]) == 0
        np.testing.assert_allclose(amps[0], 1.0 + 0j, rtol=1e-06, atol=1e-07)
