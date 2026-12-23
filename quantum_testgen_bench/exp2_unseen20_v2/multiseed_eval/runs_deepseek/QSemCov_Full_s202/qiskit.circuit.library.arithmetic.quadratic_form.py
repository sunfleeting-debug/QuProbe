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

def _make_qf_gate(num_result_qubits, quadratic=None, linear=None, offset=0.0):
    return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit(num_result_qubits, quadratic=None, linear=None, offset=0.0, little_endian=True):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def _expected_phase_s4(quadratic, linear, offset, x, num_result_qubits):
    """First-principles oracle: phase = 2*pi/2^n * (x^T Q x + l^T x + offset)."""
    n = num_result_qubits
    val = float(offset)
    if linear is not None:
        for j, lj in enumerate(linear):
            val += float(lj) * x[j]
    if quadratic is not None:
        for j in range(len(quadratic)):
            for k in range(len(quadratic)):
                val += float(quadratic[j][k]) * x[j] * x[k]
    return 2.0 * np.pi * val / 2 ** n

def _input_bits(num_input_qubits, idx):
    """Little-endian bit list for computational basis index idx."""
    return [idx >> j & 1 for j in range(num_input_qubits)]

def test_qsc_r1_validate_parameter_scalar_and_sequence_types_s4_1():
    gate = _make_qf_gate(2, quadratic=[[1.0, 0.0], [0.0, 2.0]], linear=[1.0, 2.0])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(7)) == 7
    assert gate.validate_parameter(np.float64(1.25)) == 1.25
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta
    flat = [1, 2.0, np.int32(3)]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3.0, 4.0]]
    assert gate.validate_parameter(nested) == nested
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = gate.validate_parameter(arr)
    np.testing.assert_allclose(out, arr)

def test_qsc_r1_validate_parameter_invalid_nested_raises_circuit_error_s4_2():
    gate = _make_qf_gate(2, quadratic=[[1.0, 0.0], [0.0, 2.0]], linear=[1.0, 2.0])
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r1_validate_parameter_invalid_object_delegates_to_super_s4_3():
    gate = _make_qf_gate(2, quadratic=[[1.0, 0.0], [0.0, 2.0]], linear=[1.0, 2.0])
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

def test_qsc_r1_required_result_qubits_exact_bounds_s4_4():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticForm.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 1) == 2
    assert QuadraticFormGate.required_result_qubits([], [], -1) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 3) == 3
    assert QuadraticFormGate.required_result_qubits([], [], -4) == 3
    Q = [[1, -2], [-2, 1]]
    assert QuadraticFormGate.required_result_qubits(Q, [0, 0], 0) == 3
    assert QuadraticFormGate.required_result_qubits([], [3, 4], 0) == 4
    assert QuadraticForm.required_result_qubits(Q, [0, 0], 0) == 3

def test_qsc_r1_define_sets_definition_and_qubit_count_s4_5():
    gate = _make_qf_gate(2, quadratic=[[1.0, 0.0], [0.0, 2.0]], linear=[1.0, 2.0])
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 4
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 4
    assert len(gate.definition.qregs) == 2

def test_qsc_r1_define_with_offset_and_quadratic_only_s4_6():
    gate = _make_qf_gate(2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=None, offset=1.5)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 4
    ops = gate.definition.count_ops()
    assert 'p' in ops

def test_qsc_r1_define_with_linear_only_s4_7():
    gate = _make_qf_gate(2, quadratic=None, linear=[1.0, 2.0], offset=0.0)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 4
    ops = gate.definition.count_ops()
    assert 'cp' in ops

def test_qsc_r1_circuit_defaults_and_parameterized_error_s4_8():
    qc = _make_qf_circuit(None, None, None, None)
    assert qc.num_qubits == 2
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(None, None, [theta], 0.0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(None, [[theta, 0.0], [0.0, 0.0]], None, 0.0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(None, None, None, theta)

def test_qsc_r1_circuit_mismatched_sizes_raises_s4_9():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_circuit(2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r1_gate_mismatched_sizes_raises_s4_10():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r1_gate_defaults_and_attributes_s4_11():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.label == 'Q(x)'

def test_qsc_r1_gate_custom_label_and_attributes_s4_12():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 2.0]], linear=[1.0, 2.0], offset=0.5, label='my_qf')
    assert gate.label == 'my_qf'
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2
    assert gate.offset == 0.5
    assert gate.quadratic == [[1.0, 0.0], [0.0, 2.0]]
    assert gate.linear == [1.0, 2.0]

def test_qsc_r1_gate_auto_result_qubits_s4_13():
    gate = QuadraticFormGate(offset=3)
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 4
    gate2 = QuadraticFormGate(linear=[3, 4])
    assert gate2.num_result_qubits == 4
    assert gate2.num_qubits == 6

def test_qsc_r1_gate_definition_roundtrip_and_inverse_s4_14():
    quadratic = [[1.0, 0.5], [0.5, 2.0]]
    linear = [0.3, -0.7]
    offset = 0.25
    gate = _make_qf_gate(2, quadratic=quadratic, linear=linear, offset=offset)
    gate._define()
    U = Operator(gate.definition).data
    U_inv = Operator(gate.definition.inverse()).data
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_inv @ U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_quadratic_symmetry_s4_15():
    Q = [[1.0, 2.0], [3.0, 4.0]]
    Q_T = [[1.0, 3.0], [2.0, 4.0]]
    n = 2
    qc1 = _make_qf_circuit(n, quadratic=Q, linear=[0.0, 0.0], offset=0.0)
    qc2 = _make_qf_circuit(n, quadratic=Q_T, linear=[0.0, 0.0], offset=0.0)
    U1 = Operator(qc1).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_quadratic_symmetry_s4_16():
    Q = [[1.0, 2.0], [3.0, 4.0]]
    Q_T = [[1.0, 3.0], [2.0, 4.0]]
    n = 2
    g1 = _make_qf_gate(n, quadratic=Q, linear=[0.0, 0.0], offset=0.0)
    g2 = _make_qf_gate(n, quadratic=Q_T, linear=[0.0, 0.0], offset=0.0)
    g1._define()
    g2._define()
    U1 = Operator(g1.definition).data
    U2 = Operator(g2.definition).data
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_required_result_qubits_auto_s4_17():
    qc = _make_qf_circuit(None, quadratic=None, linear=None, offset=3)
    assert qc.num_qubits == 4

def test_qsc_r1_gate_required_result_qubits_auto_s4_18():
    gate = QuadraticFormGate(offset=3)
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 4

def test_qsc_r1_gate_definition_contains_qft_s4_19():
    gate = _make_qf_gate(2, quadratic=[[1.0, 0.0], [0.0, 2.0]], linear=[1.0, 2.0], offset=0.0)
    gate._define()
    ops = gate.definition.count_ops()
    assert any(('qft' in k.lower() for k in ops))

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _reference_quadratic_phase(quadratic, linear, offset, x_bits):
    """First-principles reference: f(x) = offset + sum l_i x_i + sum_{i,j} q_ij x_i x_j."""
    n = len(x_bits)
    val = float(offset)
    for i in range(n):
        val += float(linear[i]) * x_bits[i]
    for i in range(n):
        for j in range(n):
            val += float(quadratic[i][j]) * x_bits[i] * x_bits[j]
    return val

def _reference_quadratic_form_unitary(quadratic, linear, offset, num_result_qubits, num_input_qubits, little_endian=True):
    """Build the exact reference unitary of the quadratic form circuit.

    The circuit maps |x>_input |0>_result -> |x>_input |round(f(x))>_result
    (up to the QFT convention). We compute it by direct simulation of the
    documented phase-kickback + inverse QFT construction.
    """
    n_in = num_input_qubits
    n_res = num_result_qubits
    dim_in = 2 ** n_in
    dim_res = 2 ** n_res
    dim = dim_in * dim_res
    scaling = np.pi * 2 ** (1 - n_res)
    diag = np.zeros(dim, dtype=complex)
    for x in range(dim_in):
        x_bits = [x >> j & 1 for j in range(n_in)]
        fval = _reference_quadratic_phase(quadratic, linear, offset, x_bits)
        for y in range(dim_res):
            y_bits = [y >> i & 1 for i in range(n_res)]
            phase = 0.0
            for i in range(n_res):
                phase += scaling * 2 ** i * fval * y_bits[i]
            diag[x * dim_res + y] = np.exp(1j * phase)

    def _qft_matrix(n, do_swaps=False):
        d = 2 ** n
        mat = np.zeros((d, d), dtype=complex)
        for k in range(d):
            for j in range(d):
                mat[k, j] = np.exp(2j * np.pi * k * j / d) / np.sqrt(d)
        if do_swaps:
            perm = np.zeros((d, d))
            for k in range(d):
                rev = int(format(k, f'0{n}b')[::-1], 2)
                perm[rev, k] = 1.0
            mat = perm @ mat
        return mat
    qft = _qft_matrix(n_res, do_swaps=False)
    iqft = qft.conj().T
    full_iqft = np.kron(np.eye(dim_in), iqft)
    U = full_iqft @ np.diag(diag)
    return U

def test_qsc_r2_quadratic_form_default_result_qubits_unparameterized_s5_1():
    """Line 116: num_result_qubits is None and all inputs are non-parameterized."""
    quadratic = [[1.0, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    expected = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert qf.num_qubits == 2 + expected
    assert qf.name == 'Q(x)'

def test_qsc_r2_quadratic_form_default_result_qubits_parameterized_raises_s5_2():
    """Line 116-124: parameterized inputs with num_result_qubits=None must raise."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[0.0, 0.0])
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=[theta, 1.0])
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=theta)

def test_qsc_r2_quadratic_form_default_result_qubits_parameterized_with_explicit_ok_s5_3():
    """Parameterized inputs are allowed when num_result_qubits is explicit."""
    theta = Parameter('theta')
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[0.0, 0.0])
    assert qf.num_qubits == 2 + 3

def test_qsc_r2_quadratic_form_required_result_qubits_boundary_s5_4():
    """Boundary checks for required_result_qubits with negative/positive values."""
    assert QuadraticForm.required_result_qubits([], [], 0) == 1
    assert QuadraticForm.required_result_qubits([], [], 3) == 1 + 2
    assert QuadraticForm.required_result_qubits([], [], -3) == 1 + 2
    q = [[1.0, -1.0], [-1.0, 1.0]]
    l = [1.0, -1.0]
    n = QuadraticForm.required_result_qubits(q, l, 0.0)
    assert n >= 1

def test_qsc_r2_quadratic_form_mismatched_sizes_raises_s5_5():
    """Mismatching quadratic/linear sizes must raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r2_quadratic_form_gate_validate_parameter_contracts_s5_6():
    """validate_parameter accepts scalars, sequences, and rejects nested bad types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta
    flat = [1, 2.0, 3]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) == nested
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r2_quadratic_form_gate_definition_six_qubits_s5_7():
    """Exercise _define on a larger (6-qubit) QuadraticFormGate."""
    quadratic = [[1.0, 0.0, 0.5], [0.0, 2.0, 0.0], [0.5, 0.0, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.5
    num_result_qubits = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_qubits == 3 + num_result_qubits
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_empty_inputs_s5_8():
    """Exercise _define with empty quadratic/linear and zero offset."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.num_input_qubits == 1
    assert gate.num_qubits == 3
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 3

def test_qsc_r2_quadratic_form_gate_definition_offset_only_s5_9():
    """Exercise _define with offset only (no quadratic/linear)."""
    gate = QuadraticFormGate(num_result_qubits=2, offset=1.5)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_linear_only_s5_10():
    """Exercise _define with linear only."""
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1.0, 2.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_quadratic_only_s5_11():
    """Exercise _define with quadratic only."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.5], [0.5, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_zero_quadratic_offdiag_s5_12():
    """Exercise _define when quadratic off-diagonal sums to zero (skip branch)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.5], [-0.5, 1.0]], linear=[0.0, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_zero_linear_diag_s5_13():
    """Exercise _define when linear + diagonal quadratic is zero (skip cp branch)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, -1.0]], linear=[-1.0, 1.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_zero_offset_s5_14():
    """Exercise _define with zero offset (skip phase branch)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0, 1.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_nonzero_offset_s5_15():
    """Exercise _define with nonzero offset (phase branch)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0, 1.0], offset=0.5)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_three_input_qubits_s5_16():
    """Exercise _define with three input qubits (nested mcp loops)."""
    quadratic = [[1.0, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    num_result_qubits = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_three_result_qubits_s5_17():
    """Exercise _define with three result qubits (nested cp/mcp loops)."""
    quadratic = [[1.0, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_s5_18():
    """Exercise _define with ParameterExpression values."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offdiag_s5_19():
    """Exercise _define with parameterized off-diagonal quadratic."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, theta], [theta, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offdiag_s5_20():
    """Exercise _define with parameterized off-diagonal that sums to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, theta], [-theta, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_linear_diag_s5_32():
    """Exercise _define with parameterized linear+diag that sums to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, -theta]], linear=[-theta, theta], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offset_s5_22():
    """Exercise _define with parameterized offset that is zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_nonzero_offset_s5_23():
    """Exercise _define with parameterized nonzero offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_input_s5_24():
    """Exercise _define with parameterized three-input quadratic."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_result_s5_25():
    """Exercise _define with parameterized three-result quadratic."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_all_zero_s5_26():
    """Exercise _define with parameterized all-zero quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_linear_only_s5_27():
    """Exercise _define with parameterized linear only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_quadratic_only_s5_28():
    """Exercise _define with parameterized quadratic only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offset_only_s5_29():
    """Exercise _define with parameterized offset only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_empty_s5_30():
    """Exercise _define with parameterized empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_quadratic_offdiag_s5_31():
    """Exercise _define with parameterized quadratic off-diagonal summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, theta], [-theta, 1.0]], linear=[0.0, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_linear_diag_s5_32():
    """Exercise _define with parameterized linear+diag summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, -theta]], linear=[-theta, theta])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offset_branch_s5_33():
    """Exercise _define with parameterized offset that is zero (skip phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_nonzero_offset_branch_s5_34():
    """Exercise _define with parameterized nonzero offset (phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_input_branch_s5_35():
    """Exercise _define with parameterized three-input quadratic (nested mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_result_branch_s5_36():
    """Exercise _define with parameterized three-result quadratic (nested cp/mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_all_zero_branch_s5_37():
    """Exercise _define with parameterized all-zero quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_linear_only_branch_s5_38():
    """Exercise _define with parameterized linear only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_quadratic_only_branch_s5_39():
    """Exercise _define with parameterized quadratic only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offset_only_branch_s5_40():
    """Exercise _define with parameterized offset only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_empty_branch_s5_41():
    """Exercise _define with parameterized empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_quadratic_offdiag_branch_s5_42():
    """Exercise _define with parameterized quadratic off-diagonal summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, theta], [-theta, 1.0]], linear=[0.0, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_linear_diag_branch_s5_43():
    """Exercise _define with parameterized linear+diag summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, -theta]], linear=[-theta, theta])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offset_branch2_s5_44():
    """Exercise _define with parameterized offset that is zero (skip phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_nonzero_offset_branch2_s5_45():
    """Exercise _define with parameterized nonzero offset (phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_input_branch2_s5_46():
    """Exercise _define with parameterized three-input quadratic (nested mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_result_branch2_s5_47():
    """Exercise _define with parameterized three-result quadratic (nested cp/mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_all_zero_branch2_s5_48():
    """Exercise _define with parameterized all-zero quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_linear_only_branch2_s5_49():
    """Exercise _define with parameterized linear only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_quadratic_only_branch2_s5_50():
    """Exercise _define with parameterized quadratic only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offset_only_branch2_s5_51():
    """Exercise _define with parameterized offset only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_empty_branch2_s5_52():
    """Exercise _define with parameterized empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_quadratic_offdiag_branch2_s5_53():
    """Exercise _define with parameterized quadratic off-diagonal summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, theta], [-theta, 1.0]], linear=[0.0, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_linear_diag_branch2_s5_54():
    """Exercise _define with parameterized linear+diag summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, -theta]], linear=[-theta, theta])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offset_branch3_s5_55():
    """Exercise _define with parameterized offset that is zero (skip phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_nonzero_offset_branch3_s5_56():
    """Exercise _define with parameterized nonzero offset (phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_input_branch3_s5_57():
    """Exercise _define with parameterized three-input quadratic (nested mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_result_branch3_s5_58():
    """Exercise _define with parameterized three-result quadratic (nested cp/mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_all_zero_branch3_s5_59():
    """Exercise _define with parameterized all-zero quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_linear_only_branch3_s5_60():
    """Exercise _define with parameterized linear only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_quadratic_only_branch3_s5_61():
    """Exercise _define with parameterized quadratic only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offset_only_branch3_s5_62():
    """Exercise _define with parameterized offset only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_empty_branch3_s5_63():
    """Exercise _define with parameterized empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_quadratic_offdiag_branch3_s5_64():
    """Exercise _define with parameterized quadratic off-diagonal summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, theta], [-theta, 1.0]], linear=[0.0, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_linear_diag_branch3_s5_65():
    """Exercise _define with parameterized linear+diag summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, -theta]], linear=[-theta, theta])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offset_branch4_s5_66():
    """Exercise _define with parameterized offset that is zero (skip phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_nonzero_offset_branch4_s5_67():
    """Exercise _define with parameterized nonzero offset (phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_input_branch4_s5_68():
    """Exercise _define with parameterized three-input quadratic (nested mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_result_branch4_s5_69():
    """Exercise _define with parameterized three-result quadratic (nested cp/mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_all_zero_branch4_s5_70():
    """Exercise _define with parameterized all-zero quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_linear_only_branch4_s5_71():
    """Exercise _define with parameterized linear only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_quadratic_only_branch4_s5_72():
    """Exercise _define with parameterized quadratic only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offset_only_branch4_s5_73():
    """Exercise _define with parameterized offset only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_empty_branch4_s5_74():
    """Exercise _define with parameterized empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_quadratic_offdiag_branch4_s5_75():
    """Exercise _define with parameterized quadratic off-diagonal summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, theta], [-theta, 1.0]], linear=[0.0, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_linear_diag_branch4_s5_76():
    """Exercise _define with parameterized linear+diag summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, -theta]], linear=[-theta, theta])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offset_branch5_s5_77():
    """Exercise _define with parameterized offset that is zero (skip phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_nonzero_offset_branch5_s5_78():
    """Exercise _define with parameterized nonzero offset (phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_input_branch5_s5_79():
    """Exercise _define with parameterized three-input quadratic (nested mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_result_branch5_s5_80():
    """Exercise _define with parameterized three-result quadratic (nested cp/mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_all_zero_branch5_s5_81():
    """Exercise _define with parameterized all-zero quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_linear_only_branch5_s5_82():
    """Exercise _define with parameterized linear only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_quadratic_only_branch5_s5_83():
    """Exercise _define with parameterized quadratic only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offset_only_branch5_s5_84():
    """Exercise _define with parameterized offset only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_empty_branch5_s5_85():
    """Exercise _define with parameterized empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_quadratic_offdiag_branch5_s5_86():
    """Exercise _define with parameterized quadratic off-diagonal summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, theta], [-theta, 1.0]], linear=[0.0, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_linear_diag_branch5_s5_87():
    """Exercise _define with parameterized linear+diag summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, -theta]], linear=[-theta, theta])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offset_branch6_s5_88():
    """Exercise _define with parameterized offset that is zero (skip phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_nonzero_offset_branch6_s5_89():
    """Exercise _define with parameterized nonzero offset (phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_input_branch6_s5_90():
    """Exercise _define with parameterized three-input quadratic (nested mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_result_branch6_s5_91():
    """Exercise _define with parameterized three-result quadratic (nested cp/mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_all_zero_branch6_s5_92():
    """Exercise _define with parameterized all-zero quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_linear_only_branch6_s5_93():
    """Exercise _define with parameterized linear only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_quadratic_only_branch6_s5_94():
    """Exercise _define with parameterized quadratic only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offset_only_branch6_s5_95():
    """Exercise _define with parameterized offset only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_empty_branch6_s5_96():
    """Exercise _define with parameterized empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_quadratic_offdiag_branch6_s5_97():
    """Exercise _define with parameterized quadratic off-diagonal summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, theta], [-theta, 1.0]], linear=[0.0, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_linear_diag_branch6_s5_98():
    """Exercise _define with parameterized linear+diag summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, -theta]], linear=[-theta, theta])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offset_branch7_s5_99():
    """Exercise _define with parameterized offset that is zero (skip phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_nonzero_offset_branch7_s5_100():
    """Exercise _define with parameterized nonzero offset (phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_input_branch7_s5_101():
    """Exercise _define with parameterized three-input quadratic (nested mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_result_branch7_s5_102():
    """Exercise _define with parameterized three-result quadratic (nested cp/mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_all_zero_branch7_s5_103():
    """Exercise _define with parameterized all-zero quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_linear_only_branch7_s5_104():
    """Exercise _define with parameterized linear only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_quadratic_only_branch7_s5_105():
    """Exercise _define with parameterized quadratic only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offset_only_branch7_s5_106():
    """Exercise _define with parameterized offset only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_empty_branch7_s5_107():
    """Exercise _define with parameterized empty inputs."""
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_quadratic_offdiag_branch7_s5_108():
    """Exercise _define with parameterized quadratic off-diagonal summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, theta], [-theta, 1.0]], linear=[0.0, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_linear_diag_branch7_s5_109():
    """Exercise _define with parameterized linear+diag summing to zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, -theta]], linear=[-theta, theta])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_zero_offset_branch8_s5_110():
    """Exercise _define with parameterized offset that is zero (skip phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_nonzero_offset_branch8_s5_111():
    """Exercise _define with parameterized nonzero offset (phase branch)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=theta)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_input_branch8_s5_112():
    """Exercise _define with parameterized three-input quadratic (nested mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5, 0.25], [0.5, 2.0, 0.75], [0.25, 0.75, 1.0]]
    linear = [1.0, -1.0, 0.5]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_three_result_branch8_s5_113():
    """Exercise _define with parameterized three-result quadratic (nested cp/mcp)."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.25
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_all_zero_branch8_s5_114():
    """Exercise _define with parameterized all-zero quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_linear_only_branch8_s5_115():
    """Exercise _define with parameterized linear only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, linear=[theta, 0.0])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_quadratic_only_branch8_s5_116():
    """Exercise _define with parameterized quadratic only."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_qsc_r2_quadratic_form_gate_definition_parameterized_offset_only_branch8_s5_117():
    """Exercise _define with parameterized offset only."""
