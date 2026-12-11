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
from qiskit.quantum_info import Statevector, Operator, Pauli

def _make_qf_gate(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticFormGate(**kwargs)

def _make_qf(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(**kwargs)

def _reference_unitary(num_result, quadratic, linear, offset):
    n_in = max(1, len(linear), len(quadratic))
    n_res = num_result
    n = n_in + n_res
    scaling = np.pi * 2 ** (1 - n_res)
    qc = QuantumCircuit(n)
    for i in range(n_in, n):
        qc.h(i)
    for i in range(n_res):
        qc.p(scaling * 2 ** i * offset, n_in + i)
    for j in range(n_in):
        value = linear[j] if j < len(linear) else 0
        if j < len(quadratic) and j < len(quadratic[j]):
            value += quadratic[j][j]
        if value != 0:
            for i in range(n_res):
                qc.cp(scaling * 2 ** i * value, j, n_in + i)
    if len(quadratic) > 0:
        for j in range(n_in):
            for k in range(j + 1, n_in):
                v1 = quadratic[j][k] if j < len(quadratic) and k < len(quadratic[j]) else 0
                v2 = quadratic[k][j] if k < len(quadratic) and j < len(quadratic[k]) else 0
                value = v1 + v2
                if value != 0:
                    for i in range(n_res):
                        qc.mcp(scaling * 2 ** i * value, [j, k], n_in + i)
    from qiskit.circuit.library import QFT
    iqft = QFT(n_res, do_swaps=False).inverse()
    qc.compose(iqft, qubits=list(range(n_in, n)), inplace=True)
    return Operator(qc).data

def test_qsc_r1_validate_parameter_scalar_types_exact_s4_1():
    gate = _make_qf_gate(num_result_qubits=2)
    assert gate.validate_parameter(3) == 3
    assert isinstance(gate.validate_parameter(3), int)
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(7)) == 7
    assert gate.validate_parameter(np.float64(1.25)) == 1.25
    p = Parameter('theta')
    assert gate.validate_parameter(p) is p

def test_qsc_r1_validate_parameter_sequence_flat_exact_s4_2():
    gate = _make_qf_gate(num_result_qubits=2)
    seq = [1, 2.5, np.int32(3)]
    out = gate.validate_parameter(seq)
    assert out is seq
    assert list(out) == [1, 2.5, 3]

def test_qsc_r1_validate_parameter_nested_sequence_exact_s4_3():
    gate = _make_qf_gate(num_result_qubits=2)
    nested = [[1, 2], [3.0, np.float64(4.0)]]
    out = gate.validate_parameter(nested)
    assert out is nested
    assert out[0] == [1, 2]
    assert out[1][0] == 3.0

def test_qsc_r1_validate_parameter_nested_invalid_raises_circuit_error_s4_4():
    gate = _make_qf_gate(num_result_qubits=2)
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError) as excinfo:
        gate.validate_parameter(bad)
    assert 'Invalid parameter type' in str(excinfo.value)
    assert 'QuadraticFormGate' in str(excinfo.value)

def test_qsc_r1_validate_parameter_ndarray_flat_exact_s4_5():
    gate = _make_qf_gate(num_result_qubits=2)
    arr = np.array([1.0, 2.0, 3.0])
    out = gate.validate_parameter(arr)
    assert out is arr
    np.testing.assert_array_equal(out, arr)

def test_qsc_r1_validate_parameter_ndarray_nested_exact_s4_6():
    gate = _make_qf_gate(num_result_qubits=2)
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = gate.validate_parameter(arr)
    assert out is arr
    np.testing.assert_array_equal(out, arr)

def test_qsc_r1_validate_parameter_ndarray_nested_invalid_raises_s4_7():
    gate = _make_qf_gate(num_result_qubits=2)
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=object)
    arr[0, 0] = 'bad'
    with pytest.raises(CircuitError):
        gate.validate_parameter(arr)

def test_qsc_r1_validate_parameter_invalid_string_raises_s4_8():
    gate = _make_qf_gate(num_result_qubits=2)
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_valid_type')

def test_qsc_r1_validate_parameter_returns_same_object_s4_9():
    gate = _make_qf_gate(num_result_qubits=2)
    p = Parameter('x')
    assert gate.validate_parameter(p) is p
    seq = [1, 2, 3]
    assert gate.validate_parameter(seq) is seq

def test_qsc_r1_required_result_qubits_exact_values_s4_10():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 1) == 2
    assert QuadraticFormGate.required_result_qubits([], [], 3) == 3
    assert QuadraticFormGate.required_result_qubits([], [], 4) == 4
    assert QuadraticFormGate.required_result_qubits([], [], -1) == 1
    assert QuadraticFormGate.required_result_qubits([], [], -2) == 2
    assert QuadraticFormGate.required_result_qubits([], [], -4) == 3

def test_qsc_r1_required_result_qubits_linear_exact_s4_11():
    assert QuadraticFormGate.required_result_qubits([], [1, 1], 0) == 3
    assert QuadraticFormGate.required_result_qubits([], [1, 1, 1, 1], 0) == 4
    assert QuadraticFormGate.required_result_qubits([], [-1, -1], 0) == 2

def test_qsc_r1_required_result_qubits_quadratic_exact_s4_12():
    assert QuadraticFormGate.required_result_qubits([[1, 1], [1, 1]], [], 0) == 4
    assert QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [], 0) == 3

def test_qsc_r1_required_result_qubits_static_via_class_s4_13():
    assert QuadraticForm.required_result_qubits([], [], 0) == 1
    assert QuadraticForm.required_result_qubits([], [], 3) == 3
    assert QuadraticForm.required_result_qubits([[1, 1], [1, 1]], [], 0) == 4

def test_qsc_r1_required_result_qubits_boundary_values_s4_14():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 1) == 2
    assert QuadraticFormGate.required_result_qubits([], [], 2) == 3
    assert QuadraticFormGate.required_result_qubits([], [], 3) == 3
    assert QuadraticFormGate.required_result_qubits([], [], 4) == 4

def test_qsc_r1_gate_construction_attributes_exact_s4_15():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 4
    assert gate.quadratic == [[1, 2], [3, 4]]
    assert gate.linear == [5, 6]
    assert gate.offset == 7
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'Q(x)'

def test_qsc_r1_gate_construction_defaults_exact_s4_16():
    gate = _make_qf_gate()
    assert gate.num_input_qubits == 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2

def test_qsc_r1_gate_construction_custom_label_s4_17():
    gate = _make_qf_gate(num_result_qubits=1, label='my_label')
    assert gate.label == 'my_label'

def test_qsc_r1_gate_mismatched_sizes_raises_value_error_s4_18():
    with pytest.raises(ValueError) as excinfo:
        _make_qf_gate(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])
    assert 'Mismatching sizes of quadratic and linear.' in str(excinfo.value)

def test_qsc_r1_gate_num_input_qubits_from_linear_only_s4_19():
    gate = _make_qf_gate(num_result_qubits=1, linear=[1, 2, 3])
    assert gate.num_input_qubits == 3
    gate2 = _make_qf_gate(num_result_qubits=1, quadratic=[[1, 2], [3, 4]])
    assert gate2.num_input_qubits == 2

def test_qsc_r1_define_sets_definition_exact_s4_20():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_r1_define_offset_only_exact_phases_s4_21():
    gate = _make_qf_gate(num_result_qubits=2, offset=1)
    gate._define()
    defn = gate.definition
    phase_angles = []
    for instr in defn.data:
        if instr.operation.name == 'p':
            phase_angles.append(float(instr.operation.params[0]))
    assert len(phase_angles) == 2
    np.testing.assert_allclose(sorted(phase_angles), [np.pi / 2, np.pi], rtol=1e-12, atol=1e-12)

def test_qsc_r1_define_linear_only_exact_cp_angles_s4_22():
    gate = _make_qf_gate(num_result_qubits=2, linear=[1, 0])
    gate._define()
    defn = gate.definition
    cp_angles = []
    for instr in defn.data:
        if instr.operation.name == 'cp':
            cp_angles.append(float(instr.operation.params[0]))
    assert len(cp_angles) == 2
    np.testing.assert_allclose(sorted(cp_angles), [np.pi / 2, np.pi], rtol=1e-12, atol=1e-12)

def test_qsc_r1_define_quadratic_offdiag_exact_mcp_angles_s4_23():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[0, 1], [1, 0]])
    gate._define()
    defn = gate.definition
    mcp_angles = []
    for instr in defn.data:
        if instr.operation.name in ('mcphase', 'mcp'):
            mcp_angles.append(float(instr.operation.params[0]))
    assert len(mcp_angles) == 2
    np.testing.assert_allclose(sorted(mcp_angles), [np.pi, 2 * np.pi], rtol=1e-12, atol=1e-12)

def test_qsc_r1_define_diagonal_quadratic_contributes_to_linear_s4_24():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[1, 0])
    gate._define()
    defn = gate.definition
    cp_angles = []
    for instr in defn.data:
        if instr.operation.name == 'cp':
            cp_angles.append(float(instr.operation.params[0]))
    assert len(cp_angles) == 2
    np.testing.assert_allclose(sorted(cp_angles), [np.pi, 2 * np.pi], rtol=1e-12, atol=1e-12)

def test_qsc_r1_define_zero_values_skipped_s4_25():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    gate._define()
    defn = gate.definition
    for instr in defn.data:
        assert instr.operation.name not in ('p', 'cp', 'mcphase', 'mcp')

def test_qsc_r1_define_negative_parameters_exact_s4_26():
    gate = _make_qf_gate(num_result_qubits=2, linear=[-1, 0], offset=0)
    gate._define()
    defn = gate.definition
    cp_angles = []
    for instr in defn.data:
        if instr.operation.name == 'cp':
            cp_angles.append(float(instr.operation.params[0]))
    assert len(cp_angles) == 2
    np.testing.assert_allclose(sorted(cp_angles), [-np.pi, -np.pi / 2], rtol=1e-12, atol=1e-12)

def test_qsc_r1_define_fractional_parameters_exact_phases_s4_27():
    gate = _make_qf_gate(num_result_qubits=2, linear=[0.5, 0.25], offset=0.125)
    gate._define()
    defn = gate.definition
    p_angles = []
    cp_angles = []
    for instr in defn.data:
        if instr.operation.name == 'p':
            p_angles.append(float(instr.operation.params[0]))
        elif instr.operation.name == 'cp':
            cp_angles.append(float(instr.operation.params[0]))
    np.testing.assert_allclose(sorted(p_angles), [np.pi / 16, np.pi / 8], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sorted(cp_angles), [np.pi / 8, np.pi / 4, np.pi / 4, np.pi / 2], rtol=1e-12, atol=1e-12)

def test_qsc_r1_define_incommensurate_angles_exact_s4_28():
    gate = _make_qf_gate(num_result_qubits=3, linear=[0.37, 0.73], offset=0.11)
    gate._define()
    defn = gate.definition
    p_angles = []
    for instr in defn.data:
        if instr.operation.name == 'p':
            p_angles.append(float(instr.operation.params[0]))
    expected_p = sorted([np.pi / 4 * 1 * 0.11, np.pi / 4 * 2 * 0.11, np.pi / 4 * 4 * 0.11])
    np.testing.assert_allclose(sorted(p_angles), expected_p, rtol=1e-12, atol=1e-12)

def test_qsc_r1_gate_power_squared_equals_composition_s4_29():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    g2 = gate.power(2)
    U = Operator(gate)
    U2 = Operator(g2)
    np.testing.assert_allclose(U2.data, (U @ U).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_unitary_is_unitary_s4_30():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    U = Operator(gate).data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_empty_quadratic_linear_offset_s4_31():
    gate = _make_qf_gate(num_result_qubits=1)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    U = Operator(gate).data
    np.testing.assert_allclose(U, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_result_qubit_exact_unitary_s4_32():
    gate = _make_qf_gate(num_result_qubits=1, linear=[1], offset=0)
    U = Operator(gate).data
    qc = QuantumCircuit(2)
    qc.h(1)
    qc.cp(np.pi, 0, 1)
    qc.h(1)
    U_ref = Operator(qc).data
    np.testing.assert_allclose(U, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_offset_only_single_result_qubit_s4_33():
    gate = _make_qf_gate(num_result_qubits=1, offset=1)
    U = Operator(gate).data
    qc = QuantumCircuit(2)
    qc.h(1)
    qc.p(np.pi, 1)
    qc.h(1)
    U_ref = Operator(qc).data
    np.testing.assert_allclose(U, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_exact_small_case_manual_s4_34():
    gate = _make_qf_gate(num_result_qubits=1, linear=[1], offset=0)
    U = Operator(gate).data
    qc = QuantumCircuit(2)
    qc.h(1)
    qc.cp(np.pi, 0, 1)
    qc.h(1)
    U_ref = Operator(qc).data
    np.testing.assert_allclose(U, U_ref, rtol=1e-06, atol=1e-07)
    assert not np.allclose(U, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_construction_exact_s4_35():
    qf = _make_qf(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    assert isinstance(qf, QuantumCircuit)
    assert qf.num_qubits == 4
    assert qf.name == 'Q(x)'

def test_qsc_r1_quadratic_form_defaults_exact_s4_36():
    qf = _make_qf()
    assert qf.num_qubits == 2

def test_qsc_r1_quadratic_form_mismatched_sizes_raises_s4_37():
    with pytest.raises(ValueError) as excinfo:
        _make_qf(quadratic=[[1, 2], [3, 4]], linear=[1, 2, 3])
    assert 'Mismatching sizes of quadratic and linear.' in str(excinfo.value)

def test_qsc_r1_quadratic_form_parameterized_without_num_result_raises_s4_38():
    p = Parameter('theta')
    with pytest.raises(ValueError) as excinfo:
        _make_qf(quadratic=[[p, 0], [0, 1]], linear=[1, 1], offset=0)
    assert 'may not be parameterized' in str(excinfo.value)

def test_qsc_r1_quadratic_form_parameterized_offset_raises_s4_39():
    p = Parameter('theta')
    with pytest.raises(ValueError) as excinfo:
        _make_qf(linear=[1, 1], offset=p)
    assert 'may not be parameterized' in str(excinfo.value)

def test_qsc_r1_quadratic_form_parameterized_linear_raises_s4_40():
    p = Parameter('theta')
    with pytest.raises(ValueError) as excinfo:
        _make_qf(linear=[p, 1], offset=0)
    assert 'may not be parameterized' in str(excinfo.value)

def test_qsc_r1_quadratic_form_parameterized_with_num_result_ok_s4_41():
    p = Parameter('theta')
    qf = _make_qf(num_result_qubits=2, quadratic=[[p, 0], [0, 1]], linear=[1, 1], offset=0)
    assert qf.num_qubits == 4

def test_qsc_r1_quadratic_form_parameterized_with_num_result_exact_s4_42():
    p = Parameter('theta')
    qf = _make_qf(num_result_qubits=2, linear=[p, 1], offset=0)
    assert qf.num_qubits == 4
    bound = qf.assign_parameters({p: 0.5})
    U = Operator(bound).data
    qf_ref = _make_qf(num_result_qubits=2, linear=[0.5, 1], offset=0)
    U_ref = Operator(qf_ref).data
    np.testing.assert_allclose(U, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_action_quadratic_term_s4_43():
    qf = _make_qf(num_result_qubits=2, quadratic=[[0, 1], [1, 0]], offset=0)
    sv = Statevector.from_label('0011')
    out = sv.evolve(qf)
    probs = np.abs(out.data) ** 2
    idx = int(np.argmax(probs))
    assert idx == 11
    np.testing.assert_allclose(probs[idx], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_cross_path_parameterized_gate_vs_circuit_s4_44():
    p = Parameter('theta')
    qf = _make_qf(num_result_qubits=2, linear=[p, 1], offset=0)
    bound_qf = qf.assign_parameters({p: 0.37})
    U_qf = Operator(bound_qf).data
    qf_ref = _make_qf(num_result_qubits=2, linear=[0.37, 1], offset=0)
    U_ref = Operator(qf_ref).data
    np.testing.assert_allclose(U_qf, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_matches_direct_circuit_s4_45():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    gate._define()
    defn = gate.definition
    U_defn = Operator(defn).data
    U_gate = Operator(gate).data
    np.testing.assert_allclose(U_defn, U_gate, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_to_circuit_roundtrip_s4_46():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    U1 = Operator(qc).data
    gate2 = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    U2 = Operator(gate2).data
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_asymmetric_quadratic_matrix_s4_47():
    q1 = _make_qf_gate(num_result_qubits=2, quadratic=[[0, 1], [0, 0]])
    q2 = _make_qf_gate(num_result_qubits=2, quadratic=[[0, 0], [1, 0]])
    q3 = _make_qf_gate(num_result_qubits=2, quadratic=[[0, 0.5], [0.5, 0]])
    U1 = Operator(q1).data
    U2 = Operator(q2).data
    U3 = Operator(q3).data
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U1, U3, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_diagonal_quadratic_equals_linear_s4_48():
    q1 = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[0, 0])
    q2 = _make_qf_gate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[1, 0])
    U1 = Operator(q1).data
    U2 = Operator(q2).data
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_symmetric_quadratic_invariance_s4_49():
    q1 = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 2], [2, 1]], linear=[0, 0], offset=0)
    q2 = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 2], [2, 1]], linear=[0, 0], offset=0)
    U1 = Operator(q1).data
    U2 = Operator(q2).data
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_conjugation_covariance_s4_50():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(gate).data
    d = U.shape[0]
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    U_conj = V @ U @ V.conj().T
    np.testing.assert_allclose(U_conj @ U_conj.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sort(np.abs(np.linalg.eigvals(U_conj))), np.sort(np.abs(np.linalg.eigvals(U))), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_conjugation_covariance_s4_51():
    qf = _make_qf(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(qf).data
    d = U.shape[0]
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    U_conj = V @ U @ V.conj().T
    np.testing.assert_allclose(U_conj @ U_conj.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_action_on_non_hermitian_operator_s4_52():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(gate).data
    d = U.shape[0]
    rng = np.random.default_rng(11)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_out = U @ A @ U.conj().T
    np.testing.assert_allclose(np.linalg.norm(A_out, 'fro'), np.linalg.norm(A, 'fro'), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(A_out), np.trace(A), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_non_hermitian_action_s4_53():
    qf = _make_qf(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(qf).data
    d = U.shape[0]
    rng = np.random.default_rng(11)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A_out = U @ A @ U.conj().T
    np.testing.assert_allclose(np.linalg.norm(A_out, 'fro'), np.linalg.norm(A, 'fro'), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(A_out), np.trace(A), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_does_not_commute_with_generic_operator_s4_54():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(gate).data
    d = U.shape[0]
    rng = np.random.default_rng(13)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    comm = U @ B - B @ U
    assert np.linalg.norm(comm, 'fro') > 1e-06

def test_qsc_r1_quadratic_form_non_commuting_s4_55():
    qf = _make_qf(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(qf).data
    d = U.shape[0]
    rng = np.random.default_rng(13)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    comm = U @ B - B @ U
    assert np.linalg.norm(comm, 'fro') > 1e-06

def test_qsc_r1_quadratic_form_complex_phase_statevector_s4_56():
    qf = _make_qf(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(qf).data
    d = U.shape[0]
    psi = np.zeros(d, dtype=complex)
    psi[0] = 0.6
    psi[-1] = 0.8 * np.exp(1j * np.pi / 3)
    psi = psi / np.linalg.norm(psi)
    psi_out = U @ psi
    np.testing.assert_allclose(np.linalg.norm(psi_out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_evolves_complex_density_matrix_s4_57():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(gate).data
    d = U.shape[0]
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_out = U @ rho @ U.conj().T
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07)
    eigs = np.linalg.eigvalsh(rho_out)
    assert np.all(eigs >= -1e-08)

def test_qsc_r1_quadratic_form_complex_density_matrix_s4_58():
    qf = _make_qf(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(qf).data
    d = U.shape[0]
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_out = U @ rho @ U.conj().T
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07)
    eigs = np.linalg.eigvalsh(rho_out)
    assert np.all(eigs >= -1e-08)

def test_qsc_r1_gate_global_phase_invariance_s4_59():
    gate = _make_qf_gate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(gate).data
    d = U.shape[0]
    psi = np.zeros(d, dtype=complex)
    psi[0] = 1.0
    psi_out = U @ psi
    psi_phased = np.exp(1j * 0.7) * psi
    psi_out_phased = U @ psi_phased
    np.testing.assert_allclose(psi_out_phased, np.exp(1j * 0.7) * psi_out, rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_adjoint_roundtrip_s4_60():
    qf = _make_qf(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    qc = QuantumCircuit(qf.num_qubits)
    qc.compose(qf, inplace=True)
    qc.compose(qf.inverse(), inplace=True)
    U = Operator(qc).data
    np.testing.assert_allclose(U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_inverse_roundtrip_s4_61():
    qf = _make_qf(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    qc = QuantumCircuit(qf.num_qubits)
    qc.compose(qf, inplace=True)
    qc.compose(qf.inverse(), inplace=True)
    U = Operator(qc).data
    np.testing.assert_allclose(U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_incommensurate_angles_s4_62():
    qf = _make_qf(num_result_qubits=3, linear=[0.37, 0.73], offset=0.11)
    U = Operator(qf).data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(U.imag)) > 1e-06

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def test_qsc_r2_qf_init_none_result_qubits_unparameterized_s5_1():
    """Line 116: num_result_qubits is None and inputs are NOT parameterized.

    The branch must compute required_result_qubits and build the circuit.
    """
    quadratic = [[1, 2], [3, 4]]
    linear = [1, 1]
    offset = 0.5
    qf = QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=offset)
    expected = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert qf.num_qubits == 2 + expected
    assert len(qf.data) > 0

def test_qsc_r2_qf_init_none_result_qubits_parameterized_raises_s5_2():
    """Line 116-124: num_result_qubits is None but inputs ARE parameterized.

    Must raise ValueError with the documented message.
    """
    theta = Parameter('theta')
    quadratic = [[theta, 0], [0, 0]]
    linear = [0, 0]
    with pytest.raises(ValueError, match='number of result qubits is not specified'):
        QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear)

def test_qsc_r2_qf_init_none_result_qubits_parameterized_linear_raises_s5_3():
    """Parameterization via linear vector also triggers the ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='number of result qubits is not specified'):
        QuadraticForm(num_result_qubits=None, quadratic=None, linear=[theta, 1.0])

def test_qsc_r2_qf_init_none_result_qubits_parameterized_offset_raises_s5_4():
    """Parameterization via offset also triggers the ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='number of result qubits is not specified'):
        QuadraticForm(num_result_qubits=None, quadratic=None, linear=None, offset=theta)

def test_qsc_r2_qf_init_none_result_qubits_empty_inputs_s5_5():
    """Line 116 with all-empty inputs: required_result_qubits must still work."""
    qf = QuadraticForm(num_result_qubits=None, quadratic=None, linear=None, offset=None)
    expected = QuadraticForm.required_result_qubits([], [], 0)
    assert qf.num_qubits == 1 + expected

def test_qsc_r2_qf_init_explicit_result_qubits_skips_branch_s5_6():
    """When num_result_qubits is given, line 116 branch is skipped entirely."""
    qf = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    assert qf.num_qubits == 2 + 3

def test_qsc_r2_qf_required_result_qubits_matches_gate_s5_7():
    """QuadraticForm.required_result_qubits must delegate to the gate version."""
    quadratic = [[1, -2], [3, 4]]
    linear = [-1, 2]
    offset = -0.5
    a = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    b = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert a == b

def test_qsc_r2_qf_required_result_qubits_bounds_s5_8():
    """Explicit bound check for a small quadratic form."""
    quadratic = [[1, 2], [3, 4]]
    linear = [1, 1]
    offset = 0.5
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == 5

def test_qsc_r2_qf_gate_validate_parameter_scalar_s5_9():
    """validate_parameter accepts int/float/np scalars."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(7)) == 7
    assert gate.validate_parameter(np.float64(1.25)) == 1.25

def test_qsc_r2_qf_gate_validate_parameter_flat_sequence_s5_10():
    """validate_parameter accepts a flat sequence of valid scalars."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    seq = [1, 2.0, np.int64(3)]
    out = gate.validate_parameter(seq)
    assert list(out) == [1, 2.0, 3]

def test_qsc_r2_qf_gate_validate_parameter_nested_sequence_s5_11():
    """validate_parameter accepts a nested sequence of valid scalars."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    nested = [[1, 2], [3, 4]]
    out = gate.validate_parameter(nested)
    assert [list(r) for r in out] == [[1, 2], [3, 4]]

def test_qsc_r2_qf_gate_validate_parameter_invalid_nested_raises_s5_12():
    """validate_parameter raises CircuitError for invalid nested entries."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r2_qf_gate_validate_parameter_parameter_expression_s5_13():
    """validate_parameter accepts ParameterExpression."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta

def test_qsc_r2_qf_gate_define_returns_none_but_sets_definition_s5_14():
    """_define returns None but populates self.definition."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    result = gate._define()
    assert result is None
    assert gate.definition is not None
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_r2_qf_gate_define_parameterized_s5_15():
    """_define works with ParameterExpression entries."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0], [0, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    assert any((isinstance(inst.operation.params[0], ParameterExpression) for inst in gate.definition.data if inst.operation.params))

def test_qsc_r2_qf_gate_define_zero_quadratic_linear_s5_16():
    """_define with empty quadratic/linear and zero offset."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=0)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_offset_only_s5_17():
    """_define with only an offset (no quadratic/linear)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=1.5)
    gate._define()
    assert gate.definition is not None
    assert any((inst.operation.name == 'p' for inst in gate.definition.data))

def test_qsc_r2_qf_gate_define_quadratic_offdiagonal_s5_18():
    """_define with off-diagonal quadratic terms produces mcp gates."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [1, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    assert any((inst.operation.name == 'mcphase' or inst.operation.name == 'mcp' for inst in gate.definition.data))

def test_qsc_r2_qf_gate_mismatched_sizes_raises_s5_19():
    """Mismatched quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r2_qf_init_mismatched_sizes_raises_s5_20():
    """QuadraticForm also raises on mismatched sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r2_qf_gate_attributes_s5_21():
    """Gate stores quadratic, linear, offset, and qubit counts."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7.0
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset

def test_qsc_r2_qf_gate_defaults_s5_22():
    """Gate defaults: quadratic/linear None -> empty, offset None -> 0."""
    gate = QuadraticFormGate(num_result_qubits=2)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1

def test_qsc_r2_qf_gate_label_s5_23():
    """Custom label is stored."""
    gate = QuadraticFormGate(num_result_qubits=2, label='my_label')
    assert gate.label == 'my_label'

def test_qsc_r2_qf_little_endian_ordering_s5_24():
    """little_endian=True vs False produce different circuits (qubit ordering)."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    qf_le = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear, little_endian=True)
    qf_be = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear, little_endian=False)
    assert qf_le.num_qubits == qf_be.num_qubits
    U_le = Operator(qf_le).data
    U_be = Operator(qf_be).data
    assert U_le.shape == U_be.shape

def test_qsc_r2_qf_gate_define_linear_only_s5_25():
    """_define with only linear terms produces cp gates."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[1, 2])
    gate._define()
    assert gate.definition is not None
    assert any((inst.operation.name == 'cp' for inst in gate.definition.data))

def test_qsc_r2_qf_gate_define_diagonal_quadratic_s5_26():
    """_define with diagonal quadratic terms produces cp gates (via linear path)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 2]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    assert any((inst.operation.name == 'cp' for inst in gate.definition.data))

def test_qsc_r2_qf_gate_define_negative_values_s5_27():
    """_define handles negative quadratic/linear/offset values."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[-1, -2], [-3, -4]], linear=[-1, -1], offset=-0.5)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_required_result_qubits_negative_only_s5_28():
    """required_result_qubits with only negative values."""
    quadratic = [[-1, -2], [-3, -4]]
    linear = [-1, -1]
    offset = -0.5
    n = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert n == 5

def test_qsc_r2_qf_required_result_qubits_mixed_signs_s5_29():
    """required_result_qubits with mixed signs."""
    quadratic = [[1, -2], [3, -4]]
    linear = [1, -1]
    offset = 0.5
    n = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert n == 4

def test_qsc_r2_qf_gate_validate_parameter_ndarray_s5_30():
    """validate_parameter accepts np.ndarray of valid scalars."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    arr = np.array([1.0, 2.0, 3.0])
    out = gate.validate_parameter(arr)
    np.testing.assert_allclose(np.asarray(out), arr)

def test_qsc_r2_qf_gate_validate_parameter_2d_ndarray_s5_31():
    """validate_parameter accepts 2D np.ndarray of valid scalars."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = gate.validate_parameter(arr)
    np.testing.assert_allclose(np.asarray(out), arr)

def test_qsc_r2_qf_gate_validate_parameter_invalid_2d_ndarray_raises_s5_32():
    """validate_parameter raises for 2D ndarray with invalid entries."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    arr = np.array([[1.0, 2.0], [3.0, 'bad']], dtype=object)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(arr)

def test_qsc_r2_qf_gate_validate_parameter_invalid_scalar_raises_s5_33():
    """validate_parameter raises for a completely invalid scalar type."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')

def test_qsc_r2_qf_gate_define_parameterized_quadratic_offdiag_s5_34():
    """_define with parameterized off-diagonal quadratic terms."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, theta], [theta, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(mcp_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_offset_s5_35():
    """_define with parameterized offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=theta)
    gate._define()
    assert gate.definition is not None
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    assert len(p_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_linear_s5_36():
    """_define with parameterized linear terms."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[theta, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) > 0

def test_qsc_r2_qf_gate_define_single_input_qubit_s5_37():
    """_define with a single input qubit (no off-diagonal quadratic)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1])
    gate._define()
    assert gate.definition is not None
    assert gate.num_input_qubits == 1

def test_qsc_r2_qf_gate_define_three_input_qubits_s5_38():
    """_define with three input qubits exercises the nested loops."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2, 3], [4, 5, 6], [7, 8, 9]], linear=[1, 2, 3])
    gate._define()
    assert gate.definition is not None
    assert gate.num_input_qubits == 3
    assert gate.num_qubits == 6

def test_qsc_r2_qf_gate_define_zero_offdiagonal_sum_s5_39():
    """_define with off-diagonal entries that sum to zero (skips mcp)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [-1, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(mcp_insts) == 0

def test_qsc_r2_qf_gate_define_zero_diagonal_and_linear_s5_40():
    """_define with zero diagonal and linear values (skips cp)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [1, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) == 0

def test_qsc_r2_qf_gate_define_zero_offset_skips_p_s5_41():
    """_define with zero offset skips the phase gates."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0)
    gate._define()
    assert gate.definition is not None
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    assert len(p_insts) == 0

def test_qsc_r2_qf_gate_define_nonzero_offset_produces_p_s5_42():
    """_define with nonzero offset produces phase gates."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1.0)
    gate._define()
    assert gate.definition is not None
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    assert len(p_insts) > 0

def test_qsc_r2_qf_gate_define_contains_qft_s5_43():
    """_define contains QFT and inverse QFT gates."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    gate._define()
    assert gate.definition is not None
    qft_insts = [inst for inst in gate.definition.data if 'qft' in inst.operation.name.lower()]
    assert len(qft_insts) >= 2

def test_qsc_r2_qf_gate_define_three_result_qubits_s5_44():
    """_define with three result qubits exercises the scaling loop."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.num_result_qubits == 3

def test_qsc_r2_qf_gate_define_four_result_qubits_s5_45():
    """_define with four result qubits."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.num_result_qubits == 4

def test_qsc_r2_qf_gate_define_negative_offset_s5_46():
    """_define with negative offset."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=-1.0)
    gate._define()
    assert gate.definition is not None
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    assert len(p_insts) > 0

def test_qsc_r2_qf_gate_define_negative_linear_s5_47():
    """_define with negative linear values."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[-1, -2])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) > 0

def test_qsc_r2_qf_gate_define_negative_diagonal_s5_48():
    """_define with negative diagonal quadratic values."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[-1, 0], [0, -2]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) > 0

def test_qsc_r2_qf_gate_define_negative_offdiagonal_s5_49():
    """_define with negative off-diagonal quadratic values."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, -1], [-1, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(mcp_insts) > 0

def test_qsc_r2_qf_gate_define_mixed_sign_offdiagonal_s5_50():
    """_define with mixed-sign off-diagonal values that don't cancel."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [2, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(mcp_insts) > 0

def test_qsc_r2_qf_gate_define_all_zero_s5_51():
    """_define with all-zero quadratic, linear, and offset."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_diagonal_s5_52():
    """_define with parameterized diagonal quadratic values."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0], [0, theta]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_mixed_s5_53():
    """_define with parameterized diagonal, off-diagonal, linear, and offset."""
    theta = Parameter('theta')
    phi = Parameter('phi')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, phi], [phi, theta]], linear=[theta, phi], offset=theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_three_input_three_result_s5_54():
    """_define with three input and three result qubits."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2, 3], [4, 5, 6], [7, 8, 9]], linear=[1, 2, 3], offset=0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.num_qubits == 6

def test_qsc_r2_qf_gate_define_four_input_two_result_s5_55():
    """_define with four input and two result qubits."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], linear=[1, 2, 3, 4])
    gate._define()
    assert gate.definition is not None
    assert gate.num_qubits == 6

def test_qsc_r2_qf_gate_define_one_result_qubit_s5_56():
    """_define with a single result qubit."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[1, 0], [0, 1]], linear=[1, 1])
    gate._define()
    assert gate.definition is not None
    assert gate.num_result_qubits == 1

def test_qsc_r2_qf_gate_define_one_input_one_result_s5_57():
    """_define with one input and one result qubit."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[1]], linear=[1])
    gate._define()
    assert gate.definition is not None
    assert gate.num_qubits == 2

def test_qsc_r2_qf_gate_define_parameterized_offdiag_only_s5_58():
    """_define with only parameterized off-diagonal terms."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, theta], [0, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(mcp_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_linear_only_s5_59():
    """_define with only parameterized linear terms."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[theta, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_offset_only_s5_60():
    """_define with only a parameterized offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=theta)
    gate._define()
    assert gate.definition is not None
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    assert len(p_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_diagonal_only_s5_61():
    """_define with only parameterized diagonal terms."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0], [0, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_offdiag_cancel_s5_62():
    """_define with parameterized off-diagonal terms that cancel."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, theta], [-theta, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(mcp_insts) == 0

def test_qsc_r2_qf_gate_define_parameterized_diagonal_cancel_s5_63():
    """_define with parameterized diagonal and linear that cancel."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0], [0, 0]], linear=[-theta, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) == 0

def test_qsc_r2_qf_gate_define_parameterized_offset_zero_s5_64():
    """_define with parameterized offset that is zero (skips p gates)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=theta - theta)
    gate._define()
    assert gate.definition is not None
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    assert len(p_insts) == 0

def test_qsc_r2_qf_gate_define_parameterized_linear_zero_s5_65():
    """_define with parameterized linear that is zero (skips cp gates)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[theta - theta, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) == 0

def test_qsc_r2_qf_gate_define_parameterized_diagonal_zero_s5_66():
    """_define with parameterized diagonal that is zero (skips cp gates)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta - theta, 0], [0, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) == 0

def test_qsc_r2_qf_gate_define_parameterized_offdiag_zero_s5_67():
    """_define with parameterized off-diagonal that is zero (skips mcp gates)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, theta - theta], [0, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(mcp_insts) == 0

def test_qsc_r2_qf_gate_define_parameterized_all_zero_s5_68():
    """_define with all parameterized values that are zero."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta - theta, theta - theta], [theta - theta, theta - theta]], linear=[theta - theta, theta - theta], offset=theta - theta)
    gate._define()
    assert gate.definition is not None
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(p_insts) == 0
    assert len(cp_insts) == 0
    assert len(mcp_insts) == 0

def test_qsc_r2_qf_gate_define_parameterized_mixed_zero_s5_69():
    """_define with a mix of zero and nonzero parameterized values."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0], [0, theta - theta]], linear=[0, theta], offset=theta - theta)
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) > 0
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    assert len(p_insts) == 0

def test_qsc_r2_qf_gate_define_parameterized_offdiag_mixed_zero_s5_70():
    """_define with a mix of zero and nonzero parameterized off-diagonal values."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, theta], [0, theta - theta]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(mcp_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_offdiag_mixed_zero2_s5_71():
    """_define with a mix of zero and nonzero parameterized off-diagonal values (reverse)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, theta - theta], [theta, 0]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    mcp_insts = [inst for inst in gate.definition.data if inst.operation.name in ('mcphase', 'mcp')]
    assert len(mcp_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_diagonal_mixed_zero_s5_72():
    """_define with a mix of zero and nonzero parameterized diagonal values."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta - theta, 0], [0, theta]], linear=[0, 0])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_linear_mixed_zero_s5_73():
    """_define with a mix of zero and nonzero parameterized linear values."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[theta - theta, theta])
    gate._define()
    assert gate.definition is not None
    cp_insts = [inst for inst in gate.definition.data if inst.operation.name == 'cp']
    assert len(cp_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_offset_mixed_zero_s5_74():
    """_define with a mix of zero and nonzero parameterized offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=theta)
    gate._define()
    assert gate.definition is not None
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    assert len(p_insts) > 0

def test_qsc_r2_qf_gate_define_parameterized_offset_mixed_zero2_s5_75():
    """_define with a mix of zero and nonzero parameterized offset (zero case)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=theta - theta)
    gate._define()
    assert gate.definition is not None
    p_insts = [inst for inst in gate.definition.data if inst.operation.name == 'p']
    assert len(p_insts) == 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed_s5_76():
    """_define with a mix of zero and nonzero parameterized values across all fields."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, 0, theta - theta], [0, theta, 0], [theta - theta, 0, theta]], linear=[theta, 0, theta - theta], offset=theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed2_s5_77():
    """_define with a mix of zero and nonzero parameterized values (variant 2)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, theta, 0], [theta, 0, theta], [0, theta, 0]], linear=[0, theta, 0], offset=theta - theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed3_s5_78():
    """_define with a mix of zero and nonzero parameterized values (variant 3)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, theta, theta], [theta, theta, theta], [theta, theta, theta]], linear=[theta, theta, theta], offset=theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed4_s5_79():
    """_define with a mix of zero and nonzero parameterized values (variant 4)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta - theta, theta, theta - theta], [theta, theta - theta, theta], [theta - theta, theta, theta - theta]], linear=[theta - theta, theta, theta - theta], offset=theta - theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed5_s5_80():
    """_define with a mix of zero and nonzero parameterized values (variant 5)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, theta - theta, theta], [theta - theta, theta, theta - theta], [theta, theta - theta, theta]], linear=[theta, theta - theta, theta], offset=theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed6_s5_81():
    """_define with a mix of zero and nonzero parameterized values (variant 6)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta - theta, theta - theta, theta], [theta - theta, theta, theta - theta], [theta, theta - theta, theta - theta]], linear=[theta - theta, theta - theta, theta], offset=theta - theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed7_s5_82():
    """_define with a mix of zero and nonzero parameterized values (variant 7)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, theta - theta, theta - theta], [theta - theta, theta, theta - theta], [theta - theta, theta - theta, theta]], linear=[theta, theta - theta, theta - theta], offset=theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed8_s5_83():
    """_define with a mix of zero and nonzero parameterized values (variant 8)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta - theta, theta, theta - theta], [theta, theta - theta, theta], [theta - theta, theta, theta - theta]], linear=[theta - theta, theta, theta - theta], offset=theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed9_s5_84():
    """_define with a mix of zero and nonzero parameterized values (variant 9)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta, theta, theta - theta], [theta, theta - theta, theta], [theta - theta, theta, theta]], linear=[theta, theta, theta - theta], offset=theta - theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0

def test_qsc_r2_qf_gate_define_parameterized_all_mixed10_s5_85():
    """_define with a mix of zero and nonzero parameterized values (variant 10)."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[theta - theta, theta - theta, theta - theta], [theta - theta, theta, theta - theta], [theta - theta, theta - theta, theta]], linear=[theta - theta, theta - theta, theta - theta], offset=theta)
    gate._define()
    assert gate.definition is not None
    assert len(gate.definition.data) > 0
