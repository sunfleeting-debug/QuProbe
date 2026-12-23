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
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _make_qf_gate(quadratic=None, linear=None, offset=None, num_result_qubits=None):
    """Construct a QuadraticFormGate, suppressing the deprecation-free path."""
    return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit(quadratic=None, linear=None, offset=None, num_result_qubits=None, little_endian=True):
    """Construct a (deprecated) QuadraticForm circuit, suppressing deprecation warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def _expected_quadratic_value(x, quadratic, linear, offset):
    """Evaluate x^T Q x + l^T x + offset for a binary vector x."""
    n = len(x)
    val = float(offset)
    if linear is not None:
        for i in range(n):
            val += float(linear[i]) * x[i]
    if quadratic is not None:
        for i in range(n):
            for j in range(n):
                val += float(quadratic[i][j]) * x[i] * x[j]
    return val

def _result_register_value(statevector, num_input_qubits, num_result_qubits, little_endian=True):
    """Extract the (deterministic) integer value encoded in the result register.

    The circuit is expected to map |x>|0> -> |x>|f(x) mod 2^n> up to a global
    phase.  We return the integer encoded in the result qubits (little-endian
    by default, matching the circuit's convention).
    """
    probs = np.abs(statevector.data) ** 2
    idx = int(np.argmax(probs))
    result_bits = idx >> num_input_qubits & (1 << num_result_qubits) - 1
    if not little_endian:
        rev = 0
        for b in range(num_result_qubits):
            if result_bits >> b & 1:
                rev |= 1 << num_result_qubits - 1 - b
        result_bits = rev
    return result_bits

def test_qsc_noobs_r1_required_result_qubits_exact_values_s4_1():
    """required_result_qubits must return exact bit-widths for a range of forms."""
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 1) == 2
    assert QuadraticFormGate.required_result_qubits([], [], 3) == 3
    assert QuadraticFormGate.required_result_qubits([], [], 7) == 4
    assert QuadraticFormGate.required_result_qubits([], [], -1) == 1
    assert QuadraticFormGate.required_result_qubits([], [], -2) == 2
    assert QuadraticFormGate.required_result_qubits([], [1, 1], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [], 0) == 3
    assert QuadraticFormGate.required_result_qubits([], [2, -1], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[-1, 0], [0, -1]], [], 0) == 2
    assert QuadraticForm.required_result_qubits([], [1, 1], 0) == 3
    assert QuadraticForm.required_result_qubits([[1, 0], [0, 1]], [], 0) == 3

def test_qsc_noobs_r1_required_result_qubits_parameterized_raises_s4_2():
    """Parameterized forms without explicit num_result_qubits must raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(linear=[theta], num_result_qubits=None)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(quadratic=[[theta, 0], [0, 0]], num_result_qubits=None)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(offset=theta, num_result_qubits=None)

def test_qsc_noobs_r1_validate_parameter_accepts_scalars_and_sequences_s4_3():
    """validate_parameter must accept ints, floats, numpy scalars, and nested sequences."""
    gate = _make_qf_gate(linear=[1, 2], num_result_qubits=2)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(2.25)) == 2.25
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta
    flat = [1, 2.5, np.int32(3)]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) == nested
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = gate.validate_parameter(arr)
    np.testing.assert_allclose(out, arr)

def test_qsc_noobs_r1_validate_parameter_rejects_invalid_nested_s4_4():
    """Invalid nested parameter types must raise CircuitError."""
    gate = _make_qf_gate(linear=[1, 2], num_result_qubits=2)
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)
    bad2 = [[1, object()], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad2)

def test_qsc_noobs_r1_gate_attributes_and_num_qubits_s4_5():
    """Gate must expose correct num_input_qubits, num_result_qubits, and total num_qubits."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset
    assert gate.label == 'Q(x)'
    empty_gate = _make_qf_gate()
    assert empty_gate.num_input_qubits == 1
    assert empty_gate.num_result_qubits == 1
    assert empty_gate.num_qubits == 2

def test_qsc_noobs_r1_gate_mismatched_sizes_raises_s4_6():
    """Mismatched quadratic/linear sizes must raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_gate(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_circuit(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_qsc_noobs_r1_gate_definition_is_unitary_and_correct_size_s4_7():
    """The gate definition must be a unitary circuit on the right number of qubits."""
    gate = _make_qf_gate(quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits
    op = Operator(definition)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_computes_quadratic_form_s4_8():
    """The gate must map |x>|0> -> |x>|f(x) mod 2^n> for every binary input x."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    definition = gate.definition
    op = Operator(definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = _expected_quadratic_value(x_bits, quadratic, linear, offset)
        expected_mod = int(expected) % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        assert idx & (1 << n_in) - 1 == x_int
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod, f'x={x_bits}: expected {expected_mod}, got {result_bits}'

def test_qsc_noobs_r1_gate_definition_offset_only_s4_9():
    """Offset-only form must produce a phase/constant shift on the result register."""
    offset = 3
    gate = _make_qf_gate(offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    init = QuantumCircuit(n_total)
    state = Statevector.from_instruction(init)
    out = state.evolve(op)
    probs = np.abs(out.data) ** 2
    idx = int(np.argmax(probs))
    result_bits = idx >> n_in & (1 << n_res) - 1
    assert result_bits == offset % (1 << n_res)

def test_qsc_noobs_r1_gate_definition_linear_only_s4_10():
    """Linear-only form must compute l^T x for each binary input."""
    linear = [1, 2]
    gate = _make_qf_gate(linear=linear)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = sum((linear[i] * x_bits[i] for i in range(n_in))) % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected

def test_qsc_noobs_r1_gate_definition_quadratic_only_s4_11():
    """Quadratic-only form must compute x^T Q x for each binary input."""
    quadratic = [[1, 2], [3, 4]]
    gate = _make_qf_gate(quadratic=quadratic)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = _expected_quadratic_value(x_bits, quadratic, None, 0) % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected

def test_qsc_noobs_r1_gate_definition_negative_values_s4_12():
    """Negative quadratic/linear/offset values must be handled modulo 2^n."""
    quadratic = [[-1, 0], [0, -1]]
    linear = [-2, -1]
    offset = -3
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, linear, offset))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_gate_definition_three_input_qubits_s4_13():
    """Three-input-qubit form must compute the correct quadratic value."""
    quadratic = [[1, 0, 1], [0, 2, 0], [1, 0, 1]]
    linear = [1, 0, 2]
    offset = 1
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, linear, offset))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_circuit_computes_quadratic_form_s4_14():
    """QuadraticForm circuit must map |x>|0> -> |x>|f(x) mod 2^n>."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    circuit = _make_qf_circuit(quadratic=quadratic, linear=linear, offset=offset)
    n_in = 2
    n_res = circuit.num_qubits - n_in
    n_total = circuit.num_qubits
    op = Operator(circuit)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, linear, offset))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_circuit_little_endian_false_s4_15():
    """little_endian=False must reverse the result-register bit order."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 2]
    offset = 0
    circuit_le = _make_qf_circuit(quadratic=quadratic, linear=linear, offset=offset, little_endian=True)
    circuit_be = _make_qf_circuit(quadratic=quadratic, linear=linear, offset=offset, little_endian=False)
    assert circuit_le.num_qubits == circuit_be.num_qubits
    n_in = 2
    n_res = circuit_le.num_qubits - n_in
    n_total = circuit_le.num_qubits
    op_le = Operator(circuit_le)
    op_be = Operator(circuit_be)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, linear, offset))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out_le = state.evolve(op_le)
        out_be = state.evolve(op_be)
        idx_le = int(np.argmax(np.abs(out_le.data) ** 2))
        idx_be = int(np.argmax(np.abs(out_be.data) ** 2))
        res_le = idx_le >> n_in & (1 << n_res) - 1
        res_be = idx_be >> n_in & (1 << n_res) - 1
        assert res_le == expected_mod
        rev = 0
        for b in range(n_res):
            if expected_mod >> b & 1:
                rev |= 1 << n_res - 1 - b
        assert res_be == rev

def test_qsc_noobs_r1_circuit_parameterized_with_explicit_result_qubits_s4_16():
    """Parameterized forms with explicit num_result_qubits must build successfully."""
    theta = Parameter('theta')
    circuit = _make_qf_circuit(linear=[theta, 1], num_result_qubits=3)
    assert circuit.num_qubits == 2 + 3
    assert len(circuit.parameters) == 1
    assert theta in circuit.parameters
    bound = circuit.assign_parameters({theta: 0.5})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_circuit_parameterized_quadratic_with_explicit_result_qubits_s4_17():
    """Parameterized quadratic form with explicit num_result_qubits must build."""
    theta = Parameter('theta')
    circuit = _make_qf_circuit(quadratic=[[theta, 0], [0, 1]], num_result_qubits=3)
    assert circuit.num_qubits == 2 + 3
    assert theta in circuit.parameters
    bound = circuit.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_circuit_parameterized_offset_with_explicit_result_qubits_s4_18():
    """Parameterized offset with explicit num_result_qubits must build."""
    theta = Parameter('theta')
    circuit = _make_qf_circuit(offset=theta, num_result_qubits=3)
    assert circuit.num_qubits == 1 + 3
    assert theta in circuit.parameters
    bound = circuit.assign_parameters({theta: 2.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_empty_form_identity_on_result_s4_19():
    """Empty form (all zeros) must leave the result register in |0>."""
    gate = _make_qf_gate()
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    init = QuantumCircuit(n_total)
    state = Statevector.from_instruction(init)
    out = state.evolve(op)
    probs = np.abs(out.data) ** 2
    idx = int(np.argmax(probs))
    result_bits = idx >> n_in & (1 << n_res) - 1
    assert result_bits == 0

def test_qsc_noobs_r1_gate_definition_has_qft_structure_s4_20():
    """The gate definition must contain QFT and inverse-QFT gates on the result register."""
    gate = _make_qf_gate(linear=[1, 2], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    qft_count = sum((1 for name in op_names if 'QFT' in name.upper()))
    assert qft_count >= 2, f'Expected QFT and inverse QFT, got {op_names}'

def test_qsc_noobs_r1_gate_definition_phase_gates_for_offset_s4_21():
    """Offset-only form must include phase gates on the result register."""
    gate = _make_qf_gate(offset=2, num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert any((name == 'p' for name in op_names)), f'Expected phase gates, got {op_names}'

def test_qsc_noobs_r1_gate_definition_controlled_phase_for_linear_s4_22():
    """Linear-only form must include controlled-phase gates."""
    gate = _make_qf_gate(linear=[1, 2], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert any((name == 'cp' for name in op_names)), f'Expected cp gates, got {op_names}'

def test_qsc_noobs_r1_gate_definition_skips_zero_terms_s4_23():
    """Zero-valued terms must not generate phase gates."""
    gate = _make_qf_gate(linear=[0, 0], quadratic=[[0, 0], [0, 0]], offset=0, num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert not any((name in ('p', 'cp', 'mcp') for name in op_names)), f'Zero terms should not generate phase gates, got {op_names}'

def test_qsc_noobs_r1_gate_definition_symmetric_quadratic_offdiagonal_s4_24():
    """Off-diagonal quadratic terms must be summed (Q_ij + Q_ji) in the mcp angle."""
    quadratic = [[0, 1], [1, 0]]
    gate = _make_qf_gate(quadratic=quadratic, num_result_qubits=2)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, None, 0))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_gate_definition_asymmetric_quadratic_offdiagonal_s4_25():
    """Asymmetric Q_ij != Q_ji must still use the sum Q_ij + Q_ji."""
    quadratic = [[0, 1], [3, 0]]
    gate = _make_qf_gate(quadratic=quadratic, num_result_qubits=3)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, None, 0))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_gate_definition_diagonal_quadratic_plus_linear_s4_26():
    """Diagonal quadratic terms must be added to the linear term for the same qubit."""
    quadratic = [[2, 0], [0, 3]]
    linear = [1, 1]
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, num_result_qubits=3)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, linear, 0))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_gate_definition_numpy_array_inputs_s4_27():
    """NumPy array inputs for quadratic/linear must be accepted."""
    quadratic = np.array([[1, 2], [3, 4]])
    linear = np.array([5, 6])
    offset = 7
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, linear, offset))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_gate_definition_single_input_qubit_s4_28():
    """Single-input-qubit form must work correctly."""
    quadratic = [[2]]
    linear = [1]
    offset = 1
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, linear, offset))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_gate_definition_large_offset_s4_29():
    """Large offset must be reduced modulo 2^n in the result register."""
    offset = 15
    gate = _make_qf_gate(offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    init = QuantumCircuit(n_total)
    state = Statevector.from_instruction(init)
    out = state.evolve(op)
    probs = np.abs(out.data) ** 2
    idx = int(np.argmax(probs))
    result_bits = idx >> n_in & (1 << n_res) - 1
    assert result_bits == offset % (1 << n_res)

def test_qsc_noobs_r1_gate_definition_negative_offset_s4_30():
    """Negative offset must be reduced modulo 2^n in the result register."""
    offset = -3
    gate = _make_qf_gate(offset=offset)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    init = QuantumCircuit(n_total)
    state = Statevector.from_instruction(init)
    out = state.evolve(op)
    probs = np.abs(out.data) ** 2
    idx = int(np.argmax(probs))
    result_bits = idx >> n_in & (1 << n_res) - 1
    assert result_bits == offset % (1 << n_res)

def test_qsc_noobs_r1_gate_definition_phase_sensitive_amplitude_s4_31():
    """The output state must be a computational basis state (up to global phase)."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset)
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    init = QuantumCircuit(n_total)
    init.x(0)
    state = Statevector.from_instruction(init)
    out = state.evolve(op)
    probs = np.abs(out.data) ** 2
    assert np.sum(probs > 1e-10) == 1
    np.testing.assert_allclose(np.max(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_circuit_required_result_qubits_delegation_s4_32():
    """QuadraticForm.required_result_qubits must match QuadraticFormGate's."""
    cases = [([], [], 0), ([], [], 1), ([], [1, 1], 0), ([[1, 0], [0, 1]], [], 0), ([[-1, 0], [0, -1]], [], 0), ([], [2, -1], 0)]
    for quadratic, linear, offset in cases:
        assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == QuadraticFormGate.required_result_qubits(quadratic, linear, offset)

def test_qsc_noobs_r1_gate_definition_three_result_qubits_s4_33():
    """Three-result-qubit form must compute the correct value."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    offset = 1
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=3)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, linear, offset))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_gate_definition_four_result_qubits_s4_34():
    """Four-result-qubit form must compute the correct value."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    offset = 1
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=4)
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n_total = gate.num_qubits
    op = Operator(gate.definition)
    for x_int in range(1 << n_in):
        x_bits = [x_int >> b & 1 for b in range(n_in)]
        expected = int(_expected_quadratic_value(x_bits, quadratic, linear, offset))
        expected_mod = expected % (1 << n_res)
        init = QuantumCircuit(n_total)
        for b, bit in enumerate(x_bits):
            if bit:
                init.x(b)
        state = Statevector.from_instruction(init)
        out = state.evolve(op)
        probs = np.abs(out.data) ** 2
        idx = int(np.argmax(probs))
        result_bits = idx >> n_in & (1 << n_res) - 1
        assert result_bits == expected_mod

def test_qsc_noobs_r1_gate_definition_linear_none_quadratic_none_s4_35():
    """Both quadratic and linear None must default to empty lists."""
    gate = _make_qf_gate(quadratic=None, linear=None, offset=None)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_s4_36():
    """Parameterized quadratic form must build and bind correctly."""
    theta = Parameter('theta')
    gate = _make_qf_gate(quadratic=[[theta, 0], [0, 1]], num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_linear_s4_37():
    """Parameterized linear form must build and bind correctly."""
    theta = Parameter('theta')
    gate = _make_qf_gate(linear=[theta, 1], num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 0.5})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_offset_s4_38():
    """Parameterized offset must build and bind correctly."""
    theta = Parameter('theta')
    gate = _make_qf_gate(offset=theta, num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 2.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameter_expression_s4_39():
    """ParameterExpression (not just Parameter) must be accepted."""
    theta = Parameter('theta')
    expr = 2 * theta + 1
    gate = _make_qf_gate(linear=[expr, 1], num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 0.5})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_quadratic_parameter_expression_s4_40():
    """ParameterExpression in quadratic matrix must be accepted."""
    theta = Parameter('theta')
    expr = theta + 1
    gate = _make_qf_gate(quadratic=[[expr, 0], [0, 1]], num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_offset_parameter_expression_s4_41():
    """ParameterExpression in offset must be accepted."""
    theta = Parameter('theta')
    expr = theta + 2
    gate = _make_qf_gate(offset=expr, num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_offdiagonal_s4_42():
    """ParameterExpression in off-diagonal quadratic entries must be accepted."""
    theta = Parameter('theta')
    gate = _make_qf_gate(quadratic=[[0, theta], [theta, 0]], num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_asymmetric_offdiagonal_s4_43():
    """ParameterExpression in asymmetric off-diagonal quadratic entries must be accepted."""
    theta = Parameter('theta')
    gate = _make_qf_gate(quadratic=[[0, theta], [1, 0]], num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 2.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_diagonal_quadratic_s4_44():
    """ParameterExpression in diagonal quadratic entries must be accepted."""
    theta = Parameter('theta')
    gate = _make_qf_gate(quadratic=[[theta, 0], [0, theta]], num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_linear_and_quadratic_s4_45():
    """ParameterExpression in both linear and quadratic must be accepted."""
    theta = Parameter('theta')
    gate = _make_qf_gate(quadratic=[[theta, 0], [0, 1]], linear=[theta, 1], num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_offset_and_linear_s4_46():
    """ParameterExpression in offset and linear must be accepted."""
    theta = Parameter('theta')
    gate = _make_qf_gate(linear=[theta, 1], offset=theta, num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_offset_and_quadratic_s4_47():
    """ParameterExpression in offset and quadratic must be accepted."""
    theta = Parameter('theta')
    gate = _make_qf_gate(quadratic=[[theta, 0], [0, 1]], offset=theta, num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_all_three_s4_48():
    """ParameterExpression in quadratic, linear, and offset must be accepted."""
    theta = Parameter('theta')
    gate = _make_qf_gate(quadratic=[[theta, 0], [0, 1]], linear=[theta, 1], offset=theta, num_result_qubits=3)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 1.0})
    op = Operator(bound)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_offdiagonal_zero_sum_s4_49():
    """Off-diagonal quadratic terms summing to zero must not generate mcp gates."""
    theta = Parameter('theta')
    gate = _make_qf_gate(quadratic=[[0, theta], [-theta, 0]], num_result_qubits=3)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert not any((name == 'mcp' for name in op_names)), f'Zero-sum off-diagonal should not generate mcp, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_linear_zero_s4_50():
    """Zero-valued linear terms must not generate cp gates."""
    gate = _make_qf_gate(linear=[0, 0], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert not any((name == 'cp' for name in op_names)), f'Zero linear terms should not generate cp, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_offset_zero_s4_51():
    """Zero-valued offset must not generate p gates."""
    gate = _make_qf_gate(offset=0, num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert not any((name == 'p' for name in op_names)), f'Zero offset should not generate p, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_offset_nonzero_s4_52():
    """Nonzero offset must generate p gates."""
    gate = _make_qf_gate(offset=1, num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert any((name == 'p' for name in op_names)), f'Nonzero offset should generate p, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_linear_nonzero_s4_53():
    """Nonzero linear terms must generate cp gates."""
    gate = _make_qf_gate(linear=[1, 0], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert any((name == 'cp' for name in op_names)), f'Nonzero linear terms should generate cp, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_diagonal_nonzero_s4_54():
    """Nonzero diagonal quadratic terms must generate cp gates (added to linear)."""
    gate = _make_qf_gate(quadratic=[[1, 0], [0, 0]], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert any((name == 'cp' for name in op_names)), f'Nonzero diagonal quadratic should generate cp, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_diagonal_zero_s4_55():
    """Zero diagonal quadratic terms must not generate cp gates."""
    gate = _make_qf_gate(quadratic=[[0, 0], [0, 0]], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert not any((name == 'cp' for name in op_names)), f'Zero diagonal quadratic should not generate cp, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_offdiagonal_zero_s4_56():
    """Zero off-diagonal quadratic terms must not generate mcp gates."""
    gate = _make_qf_gate(quadratic=[[1, 0], [0, 1]], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert not any((name == 'mcp' for name in op_names)), f'Zero off-diagonal quadratic should not generate mcp, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_offdiagonal_asymmetric_zero_s4_57():
    """Asymmetric off-diagonal quadratic terms summing to zero must not generate mcp."""
    gate = _make_qf_gate(quadratic=[[0, 1], [-1, 0]], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert not any((name == 'mcp' for name in op_names)), f'Zero-sum asymmetric off-diagonal quadratic should not generate mcp, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_offdiagonal_asymmetric_zero_sum_s4_58():
    """Asymmetric off-diagonal quadratic terms summing to zero must not generate mcp."""
    gate = _make_qf_gate(quadratic=[[0, 2], [-2, 0]], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert not any((name == 'mcp' for name in op_names)), f'Zero-sum asymmetric off-diagonal quadratic should not generate mcp, got {op_names}'

# === Segment 5 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _make_qf_gate_s5(quadratic=None, linear=None, offset=None, num_result_qubits=None):
    """Construct a QuadraticFormGate."""
    return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit_s5(quadratic=None, linear=None, offset=None, num_result_qubits=None, little_endian=True):
    """Construct a (deprecated) QuadraticForm circuit, suppressing deprecation warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def _expected_quadratic_value_s5(x, quadratic, linear, offset):
    """Evaluate x^T Q x + l^T x + offset for a binary vector x."""
    n = len(x)
    val = float(offset)
    if linear is not None:
        for i in range(n):
            val += float(linear[i]) * x[i]
    if quadratic is not None:
        for i in range(n):
            for j in range(n):
                val += float(quadratic[i][j]) * x[i] * x[j]
    return val

def _result_register_value_s5(statevector, num_input_qubits, num_result_qubits, little_endian=True):
    """Extract the (deterministic) integer value encoded in the result register."""
    probs = np.abs(statevector.data) ** 2
    idx = int(np.argmax(probs))
    result_bits = idx >> num_input_qubits & (1 << num_result_qubits) - 1
    if not little_endian:
        rev = 0
        for b in range(num_result_qubits):
            if result_bits >> b & 1:
                rev |= 1 << num_result_qubits - 1 - b
        result_bits = rev
    return result_bits

def _phase_gate_names():
    """Names of phase-like gates that may implement the quadratic phase."""
    return ('mcp', 'mcphase', 'cp', 'p', 'phase')

def test_qsc_noobs_r1_gate_definition_mcp_for_quadratic_s5_1():
    """Quadratic-only form must include multi-controlled-phase gates."""
    gate = _make_qf_gate_s5(quadratic=[[1, 2], [3, 4]], num_result_qubits=2)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert any((name in _phase_gate_names() for name in op_names)), f'Expected phase gates, got {op_names}'

def test_qsc_noobs_r1_gate_definition_parameterized_quadratic_offdiagonal_nonzero_sum_s5_2():
    """Off-diagonal quadratic terms with nonzero sum must generate phase gates."""
    theta = Parameter('theta')
    gate = _make_qf_gate_s5(quadratic=[[0, theta], [theta, 0]], num_result_qubits=3)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert any((name in _phase_gate_names() for name in op_names)), f'Nonzero-sum off-diagonal should generate phase gates, got {op_names}'

# === Segment 6 ===
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _build_legacy_quadratic_form(*args, **kwargs):
    """Instantiate the deprecated QuadraticForm while silencing the deprecation warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(*args, **kwargs)

def _phase_from_statevector(sv: Statevector, num_result_qubits: int) -> float:
    """Extract the phase angle (mod 2*pi) encoded in the result register of a Q(x) state.

    The result register is assumed to be in the last `num_result_qubits` qubits and to
    hold a computational basis state |k> (little-endian). The phase is 2*pi*k / 2^n.
    """
    data = np.asarray(sv.data, dtype=complex)
    idx = int(np.argmax(np.abs(data)))
    assert abs(data[idx]) > 1e-06, 'statevector has no dominant amplitude'
    num_total = int(np.log2(data.shape[0]))
    num_input = num_total - num_result_qubits
    k = idx >> num_input
    return 2 * np.pi * k / 2 ** num_result_qubits

def _expected_phase_s6(quadratic, linear, offset, x_bits):
    """Reference quadratic form value f(x) = x^T Q x + l^T x + offset."""
    n = len(x_bits)
    val = float(offset)
    for j in range(n):
        val += float(linear[j]) * x_bits[j]
        for k in range(n):
            val += float(quadratic[j][k]) * x_bits[j] * x_bits[k]
    return val

def test_qsc_noobs_r2_quadratic_form_parameterized_requires_result_qubits_s6_1():
    """Line 116 branch: parameterized quadratic/linear/offset with num_result_qubits=None raises."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _build_legacy_quadratic_form(quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[0.0, 0.0], offset=0.0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _build_legacy_quadratic_form(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[theta, 0.0], offset=0.0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _build_legacy_quadratic_form(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[0.0, 0.0], offset=theta)

def test_qsc_noobs_r2_quadratic_form_parameterized_with_explicit_result_qubits_s6_2():
    """Providing num_result_qubits explicitly bypasses the parameterized check."""
    theta = Parameter('theta')
    qf = _build_legacy_quadratic_form(num_result_qubits=3, quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[0.0, 0.0], offset=0.0)
    assert qf.num_qubits == 5
    params = qf.parameters
    assert theta in params

def test_qsc_noobs_r2_quadratic_form_non_parameterized_auto_result_qubits_s6_3():
    """Non-parameterized inputs auto-compute num_result_qubits via required_result_qubits."""
    quadratic = [[1.0, 0.0], [0.0, 2.0]]
    linear = [1.0, 0.0]
    offset = 0.0
    qf = _build_legacy_quadratic_form(quadratic=quadratic, linear=linear, offset=offset)
    expected = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert qf.num_qubits == 2 + expected

def test_qsc_noobs_r2_quadratic_form_gate_validate_parameter_contracts_s6_4():
    """validate_parameter accepts scalars, sequences, and nested sequences; rejects bad types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta
    flat = [1, 2.0, 3]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3.0, 4]]
    assert gate.validate_parameter(nested) == nested
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')

def test_qsc_noobs_r2_quadratic_form_gate_define_structure_s6_5():
    """_define produces a circuit with QFT, phase gates, and inverse QFT."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.5], [0.5, 2.0]], linear=[1.0, -0.5], offset=0.25)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits
    op_names = [inst.operation.name for inst in definition.data]
    assert any(('qft' in name.lower() for name in op_names))
    assert any((name in ('p', 'cp', 'mcp') for name in op_names))

def test_qsc_noobs_r2_quadratic_form_required_result_qubits_bounds_s6_6():
    """required_result_qubits matches the documented bound formula."""
    assert QuadraticForm.required_result_qubits([], [], 0.0) == 1
    assert QuadraticForm.required_result_qubits([], [], 3.0) == 1 + max(int(np.ceil(np.log2(1))), int(np.ceil(np.log2(4))))
    assert QuadraticForm.required_result_qubits([], [], -3.0) == 1 + max(int(np.ceil(np.log2(3))), int(np.ceil(np.log2(1))))
    q = [[1.0, -2.0], [0.5, 1.0]]
    l = [1.0, -1.0]
    off = 0.5
    expected = QuadraticForm.required_result_qubits(q, l, off)
    assert expected >= 1

def test_qsc_noobs_r2_quadratic_form_gate_required_result_qubits_matches_legacy_s6_7():
    """QuadraticFormGate.required_result_qubits agrees with QuadraticForm.required_result_qubits."""
    q = [[1.0, -2.0], [0.5, 1.0]]
    l = [1.0, -1.0]
    off = 0.5
    assert QuadraticFormGate.required_result_qubits(q, l, off) == QuadraticForm.required_result_qubits(q, l, off)

def test_qsc_noobs_r2_quadratic_form_mismatched_sizes_raises_s6_8():
    """Mismatched quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _build_legacy_quadratic_form(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])
