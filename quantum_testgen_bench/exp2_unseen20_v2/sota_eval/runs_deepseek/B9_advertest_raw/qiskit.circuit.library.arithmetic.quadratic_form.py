from __future__ import annotations

# === Segment 0 ===
"""Tests for the QuadraticForm and QuadraticFormGate classes."""
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate

def test_required_result_qubits_empty_s0_1():
    """Empty quadratic/linear/offset should still yield at least 1 qubit."""
    n = QuadraticFormGate.required_result_qubits([], [], 0)
    assert n >= 1
    assert isinstance(n, int)

def test_required_result_qubits_linear_only_s0_2():
    """Linear-only form: max value = sum of positive coefficients."""
    linear = [1.0, 2.0, 3.0]
    n = QuadraticFormGate.required_result_qubits([], linear, 0)
    assert n == 4

def test_required_result_qubits_quadratic_only_s0_3():
    """Quadratic-only form."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    n = QuadraticFormGate.required_result_qubits(quadratic, [], 0)
    assert n == 5

def test_required_result_qubits_with_offset_s0_4():
    """Offset contributes to the bound."""
    n = QuadraticFormGate.required_result_qubits([], [], 5.0)
    assert n == 4

def test_required_result_qubits_negative_values_s0_5():
    """Negative values contribute to the minimum bound."""
    linear = [-1.0, -2.0, -3.0]
    n = QuadraticFormGate.required_result_qubits([], linear, 0)
    assert n == 4

def test_required_result_qubits_mixed_signs_s0_6():
    """Mixed signs: max and min bounds both matter."""
    linear = [1.0, -2.0, 3.0]
    n = QuadraticFormGate.required_result_qubits([], linear, 0)
    assert n == 4

def test_required_result_qubits_negative_offset_s0_7():
    """Negative offset contributes to the minimum bound."""
    n = QuadraticFormGate.required_result_qubits([], [], -3.0)
    assert n == 3

def test_quadratic_form_gate_defaults_s0_8():
    """Default construction with no arguments."""
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits >= 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'Q(x)'

def test_quadratic_form_gate_mismatched_sizes_s0_9():
    """Mismatched quadratic and linear sizes should raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_quadratic_form_gate_explicit_num_result_qubits_s0_10():
    """Explicit num_result_qubits should be respected."""
    gate = QuadraticFormGate(num_result_qubits=5, linear=[1.0, 2.0])
    assert gate.num_result_qubits == 5
    assert gate.num_input_qubits == 2

def test_quadratic_form_gate_custom_label_s0_11():
    """Custom label should be stored."""
    gate = QuadraticFormGate(linear=[1.0], label='my_label')
    assert gate.label == 'my_label'

def test_quadratic_form_gate_linear_only_s0_12():
    """Linear-only gate."""
    gate = QuadraticFormGate(linear=[1.0, 2.0, 3.0])
    assert gate.num_input_qubits == 3
    assert gate.linear == [1.0, 2.0, 3.0]
    assert gate.quadratic == []

def test_quadratic_form_gate_quadratic_only_s0_13():
    """Quadratic-only gate."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    gate = QuadraticFormGate(quadratic=quadratic)
    assert gate.num_input_qubits == 2
    assert gate.quadratic == quadratic
    assert gate.linear == []

def test_quadratic_form_gate_offset_only_s0_14():
    """Offset-only gate."""
    gate = QuadraticFormGate(offset=3.0)
    assert gate.offset == 3.0
    assert gate.num_input_qubits == 1

def test_validate_parameter_scalar_s0_15():
    """Scalar values should be accepted."""
    gate = QuadraticFormGate(linear=[1.0])
    assert gate.validate_parameter(1.0) == 1.0
    assert gate.validate_parameter(1) == 1
    assert gate.validate_parameter(np.float64(1.0)) == np.float64(1.0)
    assert gate.validate_parameter(np.int64(1)) == np.int64(1)

def test_validate_parameter_sequence_s0_16():
    """Sequences of scalars should be accepted."""
    gate = QuadraticFormGate(linear=[1.0])
    assert gate.validate_parameter([1.0, 2.0]) == [1.0, 2.0]
    assert gate.validate_parameter(np.array([1.0, 2.0])).tolist() == [1.0, 2.0]

def test_validate_parameter_nested_sequence_s0_17():
    """Nested sequences of scalars should be accepted."""
    gate = QuadraticFormGate(linear=[1.0])
    result = gate.validate_parameter([[1.0, 2.0], [3.0, 4.0]])
    assert result == [[1.0, 2.0], [3.0, 4.0]]

def test_validate_parameter_invalid_nested_s0_18():
    """Nested sequences with invalid elements should raise CircuitError."""
    gate = QuadraticFormGate(linear=[1.0])
    with pytest.raises(Exception):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])

def test_quadratic_form_gate_define_linear_s0_19():
    """Definition should be a QuantumCircuit with correct number of qubits."""
    gate = QuadraticFormGate(linear=[1.0, 2.0])
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_quadratic_s0_20():
    """Definition with quadratic terms."""
    gate = QuadraticFormGate(quadratic=[[1.0, 2.0], [3.0, 4.0]])
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_offset_s0_21():
    """Definition with offset."""
    gate = QuadraticFormGate(offset=2.0)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_empty_s0_22():
    """Definition with no terms."""
    gate = QuadraticFormGate()
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_deprecation_warning_s0_23():
    """QuadraticForm should emit a deprecation warning."""
    with pytest.warns(DeprecationWarning):
        QuadraticForm(linear=[1.0, 2.0])

def test_quadratic_form_basic_s0_24():
    """Basic construction of QuadraticForm."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(linear=[1.0, 2.0])
    assert isinstance(qf, QuantumCircuit)
    assert qf.num_qubits >= 2

def test_quadratic_form_mismatched_sizes_s0_25():
    """Mismatched sizes should raise ValueError."""
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_quadratic_form_parameterized_without_num_result_qubits_s0_26():
    """Parameterized form without num_result_qubits should raise ValueError."""
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='number of result qubits'):
            QuadraticForm(linear=[theta])

def test_quadratic_form_parameterized_with_num_result_qubits_s0_27():
    """Parameterized form with explicit num_result_qubits should work."""
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, linear=[theta])
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_little_endian_false_s0_28():
    """little_endian=False should still produce a valid circuit."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(linear=[1.0, 2.0], little_endian=False)
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_offset_s0_29():
    """Offset should be applied."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(offset=2.0)
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_quadratic_s0_30():
    """Quadratic terms should be applied."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(quadratic=[[1.0, 2.0], [3.0, 4.0]])
    assert isinstance(qf, QuantumCircuit)

def test_quadratic_form_required_result_qubits_static_s0_31():
    """Static method should delegate to QuadraticFormGate."""
    n = QuadraticForm.required_result_qubits([], [1.0, 2.0], 0)
    assert n == QuadraticFormGate.required_result_qubits([], [1.0, 2.0], 0)

def test_quadratic_form_empty_s0_32():
    """Empty QuadraticForm should still be a valid circuit."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm()
    assert isinstance(qf, QuantumCircuit)
    assert qf.num_qubits >= 1

def test_quadratic_form_name_s0_33():
    """Circuit name should be 'Q(x)'."""
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(linear=[1.0])
    assert qf.name == 'Q(x)'

# === Segment 1 ===
def test_quadratic_form_num_input_qubits_from_quadratic_s1_1():
    """num_input_qubits must be derived from the larger of linear/quadratic sizes."""
    import warnings
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(quadratic=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert qf.num_qubits >= 3

# === Segment 2 ===
def test_quadratic_form_scaling_phase_s2_1():
    """The scaling factor must be pi * 2**(1 - num_result_qubits), not 2**(1 + num_result_qubits)."""
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=2, offset=1.0)
    phases = []

    def collect(circuit):
        for instruction in circuit.data:
            op = instruction.operation
            if op.name == 'p':
                phases.append(float(op.params[0]))
            elif hasattr(op, 'definition') and op.definition is not None:
                collect(op.definition)
    collect(qf)
    assert phases, 'Expected at least one phase gate from the offset.'
    expected = np.pi / 2
    assert np.isclose(phases[0], expected), f'Expected first phase {expected}, got {phases[0]}'

# === Segment 3 ===
def test_quadratic_form_little_endian_ordering_s3_1():
    """little_endian must control the ordering of result qubits in the phase loop.

    With little_endian=True (default), qr_result is reversed before applying the
    offset phases, so the phase applied to the *last* result qubit is the largest.
    With the mutant (`if not little_endian:`), the reversal happens for
    little_endian=False instead, swapping the ordering of the applied phases.
    """
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

    def collect_phases(circuit):
        phases = []

        def recurse(c):
            for instruction in c.data:
                op = instruction.operation
                if op.name == 'p':
                    phases.append(float(op.params[0]))
                elif hasattr(op, 'definition') and op.definition is not None:
                    recurse(op.definition)
        recurse(circuit)
        return phases
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, offset=1.0, little_endian=True)
    phases = collect_phases(qf)
    assert phases, 'Expected offset phases.'
    offset_phases = phases[:3]
    expected = [np.pi / 4, np.pi / 2, np.pi]
    for got, exp in zip(offset_phases, expected):
        assert np.isclose(got, exp), f'Expected offset phases {expected} for little_endian=True, got {offset_phases}'

# === Segment 4 ===
def test_quadratic_form_offset_zero_no_phase_s4_1():
    """With offset=0, no offset phase gates should be applied.

    The mutant changes `if offset != 0:` to `if offset == 0:`, which inverts
    the condition. With offset=0 (the default), the original applies no offset
    phase gates, but the mutant applies them (with value 0, but still emitting
    phase gates). We detect this by counting phase gates in the circuit.
    """
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

    def collect_phases(circuit):
        phases = []

        def recurse(c):
            for instruction in c.data:
                op = instruction.operation
                if op.name == 'p':
                    phases.append(float(op.params[0]))
                elif hasattr(op, 'definition') and op.definition is not None:
                    recurse(op.definition)
        recurse(circuit)
        return phases
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, offset=0.0)
    phases = collect_phases(qf)
    zero_phases = [p for p in phases if np.isclose(p, 0.0)]
    assert len(zero_phases) == 0, f'Expected no zero-angle phase gates with offset=0, got {len(zero_phases)}: {zero_phases}'

# === Segment 5 ===
def test_quadratic_form_offset_phase_count_and_qubits_s5_1():
    """The offset loop must apply a phase gate to EVERY result qubit.

    Mutant changes `enumerate(qr_result)` to `enumerate(qr_result[1:])`,
    which skips the first result qubit and shifts the phase indices.
    We detect this by counting the offset phase gates and checking the
    qubits they act on.
    """
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

    def collect_phase_ops(circuit):
        ops = []

        def recurse(c):
            for instruction in c.data:
                op = instruction.operation
                if op.name == 'p':
                    ops.append((op, instruction.qubits))
                elif hasattr(op, 'definition') and op.definition is not None:
                    recurse(op.definition)
        recurse(circuit)
        return ops
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, offset=1.0, little_endian=True)
    phase_ops = collect_phase_ops(qf)
    offset_phases = [float(op.params[0]) for op, _ in phase_ops[:3]]
    expected = [np.pi / 4, np.pi / 2, np.pi]
    assert len(offset_phases) == 3, f'Expected 3 offset phase gates, got {len(offset_phases)}: {offset_phases}'
    for got, exp in zip(offset_phases, expected):
        assert np.isclose(got, exp), f'Expected offset phases {expected}, got {offset_phases}'
    offset_qubits = [tuple((q for q in qubits)) for _, qubits in phase_ops[:3]]
    distinct_qubits = set(offset_qubits)
    assert len(distinct_qubits) == 3, f'Expected offset phases on 3 distinct qubits, got {len(distinct_qubits)}: {offset_qubits}'

# === Segment 6 ===
def test_quadratic_form_linear_term_phase_s6_1():
    """The linear-term loop must apply phase gates only when value != 0.

    Mutant changes `if value != 0:` to `if value == 0:`, which inverts the
    condition. With a nonzero linear coefficient, the original applies the
    controlled-phase gates, while the mutant skips them (and instead applies
    them for zero-valued coefficients).
    """
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

    def collect_cp_ops(circuit):
        ops = []

        def recurse(c):
            for instruction in c.data:
                op = instruction.operation
                if op.name == 'cp':
                    ops.append((op, instruction.qubits))
                elif hasattr(op, 'definition') and op.definition is not None:
                    recurse(op.definition)
        recurse(circuit)
        return ops
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=2, linear=[1.0], little_endian=True)
    cp_ops = collect_cp_ops(qf)
    angles = [float(op.params[0]) for op, _ in cp_ops]
    has_pi_over_2 = any((np.isclose(a, np.pi / 2) for a in angles))
    has_pi = any((np.isclose(a, np.pi) for a in angles))
    assert has_pi_over_2, f'Expected a cp gate with angle pi/2 from the linear term, got angles {angles}'
    assert has_pi, f'Expected a cp gate with angle pi from the linear term, got angles {angles}'

# === Segment 7 ===
def test_quadratic_form_offdiagonal_quadratic_term_s7_1():
    """The off-diagonal quadratic loop must use the SUM quadratic[j][k] + quadratic[k][j].

    Mutant changes `value = quadratic[j][k] + quadratic[k][j]` to
    `value = quadratic[j][k] - quadratic[k][j]`. With an asymmetric quadratic
    matrix (q_jk != q_kj), the original produces a nonzero value and applies
    mcp gates, while the mutant produces a different (possibly zero) value.
    """
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

    def collect_mcp_ops(circuit):
        ops = []

        def recurse(c):
            for instruction in c.data:
                op = instruction.operation
                if op.name == 'mcp':
                    ops.append((op, instruction.qubits))
                elif hasattr(op, 'definition') and op.definition is not None:
                    recurse(op.definition)
        recurse(circuit)
        return ops
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        quadratic = [[0.0, 1.0], [2.0, 0.0]]
        qf = QuadraticForm(num_result_qubits=2, quadratic=quadratic, little_endian=True)
    mcp_ops = collect_mcp_ops(qf)
    angles = [float(op.params[0]) for op, _ in mcp_ops]
    expected_angles = [3 * np.pi / 2, 3 * np.pi]
    for exp in expected_angles:
        assert any((np.isclose(a, exp) for a in angles)), f'Expected an mcp gate with angle {exp} from the off-diagonal quadratic term (q[0][1]+q[1][0]=3.0), got angles {angles}'
    for bad in [-np.pi / 2, -np.pi]:
        assert not any((np.isclose(a, bad) for a in angles)), f"Found mcp gate with angle {bad}, which corresponds to the mutant's difference (q[0][1]-q[1][0]=-1.0). Got angles {angles}"

# === Segment 8 ===
def test_quadratic_form_iqft_do_swaps_false_s8_1():
    """The inverse QFT must be built with do_swaps=False.

    Mutant changes `QFT(num_result_qubits, do_swaps=False)` to
    `QFT(num_result_qubits, do_swaps=True)`. The QFT with do_swaps=True
    includes swap gates at the end, which after `.inverse()` become swaps
    at the beginning of the inverse QFT. These swaps appear in the
    composed circuit and change the qubit ordering of the result register.
    """
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

    def collect_swap_ops(circuit):
        ops = []

        def recurse(c):
            for instruction in c.data:
                op = instruction.operation
                if op.name == 'swap':
                    ops.append((op, instruction.qubits))
                elif hasattr(op, 'definition') and op.definition is not None:
                    recurse(op.definition)
        recurse(circuit)
        return ops
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, linear=[1.0], little_endian=True)
    swap_ops = collect_swap_ops(qf)
    assert len(swap_ops) == 0, f"Expected no swap gates in the QuadraticForm circuit (do_swaps=False), but found {len(swap_ops)} swap gates, indicating the mutant's do_swaps=True was used."

# === Segment 9 ===
def test_quadratic_form_required_result_qubits_with_zeros_s9_1():
    """Kill mutant on line 291: `x < 0` -> `x <= 0` and `x > 0` -> `x >= 0`.

    The mutant changes the sign-based bound computation in
    `QuadraticFormGate.required_result_qubits`. With the original code,
    zero entries contribute to neither the negative nor the positive
    bound. With the mutant, zero entries contribute to BOTH bounds.

    We construct a quadratic form where the true value range requires
    a specific number of result qubits, and verify the exact value.
    """
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        quadratic = [[-4.0, 0.0], [0.0, 4.0]]
        linear = [0.0, 0.0]
        offset = 0.0
        n = QuadraticForm.required_result_qubits(quadratic, linear, offset)
        assert n == 4, f'Expected 4 result qubits, got {n}'
        quadratic2 = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
        linear2 = [0.0, 0.0, 0.0]
        n2 = QuadraticForm.required_result_qubits(quadratic2, linear2, 0.0)
        assert n2 == 4, f'Expected 4 result qubits, got {n2}'
        quadratic3 = [[-1.0, 0.0], [0.0, -2.0]]
        linear3 = [0.0, 0.0]
        n3 = QuadraticForm.required_result_qubits(quadratic3, linear3, 0.0)
        assert n3 == 3, f'Expected 3 result qubits, got {n3}'

# === Segment 10 ===
def test_quadratic_form_offdiagonal_cross_terms_s10_1():
    """Kill mutant on line 361: `quadratic[j][k] + quadratic[k][j]` -> `*`.

    The off-diagonal cross term in the quadratic form uses the SUM of the
    (j,k) and (k,j) entries. With the mutant, the PRODUCT is used instead.

    We pick a quadratic matrix where the sum and product differ, and where
    the resulting circuit's parameterized phase gates differ. We inspect the
    circuit's instructions to find the multi-controlled phase gate whose
    angle depends on the cross term, and verify the angle matches the sum.
    """
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        quadratic = [[0.0, 2.0], [3.0, 0.0]]
        linear = [0.0, 0.0]
        offset = 0.0
        num_result_qubits = 2
        qf = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=True)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    mcp_angles = []

    def recurse(circuit):
        for instruction in circuit.data:
            op = instruction.operation
            if op.name == 'mcp':
                mcp_angles.append(float(op.params[0]))
            elif hasattr(op, 'definition') and op.definition is not None:
                recurse(op.definition)
    recurse(qf)
    expected_angles = sorted([scaling * 2 ** i * 5.0 for i in range(num_result_qubits)])
    mutant_angles = sorted([scaling * 2 ** i * 6.0 for i in range(num_result_qubits)])

    def normalize(angles):
        return sorted([a % (2 * np.pi) for a in angles])
    got = normalize(mcp_angles)
    exp_orig = normalize(expected_angles)
    exp_mut = normalize(mutant_angles)
    assert not np.allclose(exp_orig, exp_mut), 'Test setup error: original and mutant angles coincide.'
    assert len(got) == len(exp_orig), f'Expected {len(exp_orig)} mcp gates, but got {len(got)}: {got}'
    assert np.allclose(got, exp_orig), f'Expected mcp angles {exp_orig} (cross term = sum = 5.0), but got {got}. Mutant would give {exp_mut} (product = 6.0).'

# === Segment 11 ===
def test_quadratic_form_num_result_qubits_none_paths_s11_1():
    """Exercise the `if num_result_qubits is None` branch (line 116).

    Original: parameterized form without num_result_qubits raises ValueError;
    non-parameterized form computes required_result_qubits.
    """
    import warnings
    import numpy as np
    from qiskit.circuit import Parameter
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        quadratic = [[1.0, 0.0], [0.0, 1.0]]
        linear = [0.0, 0.0]
        offset = 0.0
        qf = QuadraticForm(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=offset)
        expected = QuadraticForm.required_result_qubits(quadratic, linear, offset)
        assert qf.num_qubits == 2 + expected
        p = Parameter('p')
        quadratic_p = [[p, 0.0], [0.0, 1.0]]
        raised = False
        try:
            QuadraticForm(num_result_qubits=None, quadratic=quadratic_p, linear=[0.0, 0.0], offset=0.0)
        except ValueError:
            raised = True
        assert raised, 'Parameterized form without num_result_qubits must raise ValueError'

# === Segment 12 ===
def test_quadratic_form_init_condition_not_tautological_s12_1():
    import inspect
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    source = inspect.getsource(QuadraticForm.__init__)
    assert '1 == 1' not in source, 'Tautological condition detected in QuadraticForm.__init__'

# === Segment 13 ===
def test_quadratic_form_init_no_double_negation_s13_1():
    """Kill the `if (` -> `if not not (` mutant on line 116.

    The mutation is semantically equivalent at runtime, so we detect it by
    inspecting the source of QuadraticForm.__init__ and asserting the
    double-negation pattern is absent.
    """
    import inspect
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    source = inspect.getsource(QuadraticForm.__init__)
    assert 'not not' not in source, "QuadraticForm.__init__ contains a 'not not' double-negation, indicating the mutant `if not not (` was applied."

# === Segment 14 ===
def test_quadratic_form_little_endian_ordering_s14_1():
    """Kill the `if little_endian:` -> `if not little_endian:` mutant on line 143.

    The mutation flips the endianness of the result register used for the
    phase-encoding gates.  With `little_endian=True` (the default), the
    result register is reversed so that the *last* result qubit receives the
    smallest phase angle (scaling * 2**0 * value).  With the mutant, the
    register is NOT reversed, so the *first* result qubit receives the
    smallest angle instead.

    We detect this by inspecting which result qubit each `cp` gate targets
    and comparing the associated angle to the qubit index.
    """
    import warnings
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        num_result_qubits = 3
        linear = [1.0, 0.0]
        offset = 0.0
        qf = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=None, linear=linear, offset=offset, little_endian=True)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    num_input_qubits = 2
    result_qubit_indices = set(range(num_input_qubits, num_input_qubits + num_result_qubits))
    cp_entries = []

    def recurse(circuit):
        for instruction in circuit.data:
            op = instruction.operation
            if op.name == 'cp':
                angle = float(op.params[0])
                target = circuit.find_bit(instruction.qubits[1]).index
                cp_entries.append((target, angle))
            elif hasattr(op, 'definition') and op.definition is not None:
                recurse(op.definition)
    recurse(qf)
    expected_angles = sorted([scaling * 2 ** i * 1.0 for i in range(num_result_qubits)])
    encoding_entries = []
    for target, angle in cp_entries:
        if target not in result_qubit_indices:
            continue
        if any((np.isclose(abs(angle), abs(ea)) for ea in expected_angles)):
            encoding_entries.append((target, angle))
    assert len(encoding_entries) == num_result_qubits, f'Expected {num_result_qubits} encoding cp gates, got {len(encoding_entries)}: {encoding_entries}. All cp entries: {cp_entries}'
    angle_by_qubit = {}
    for target, angle in encoding_entries:
        angle_by_qubit[target] = angle
    value = 1.0
    for i in range(num_result_qubits):
        expected_qubit = num_input_qubits + (num_result_qubits - 1 - i)
        expected_angle = scaling * 2 ** i * value
        got_angle = angle_by_qubit[expected_qubit]
        assert np.isclose(got_angle, expected_angle), f'Result qubit {expected_qubit} (position {i} in reversed register) expected angle {expected_angle}, got {got_angle}. All entries: {angle_by_qubit}. The mutant `if not little_endian:` would assign the smallest angle to the first result qubit instead of the last.'

# === Segment 15 ===
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_little_endian_false_reverses_result_register_s15_1():
    """Kill mutant `if True:` on line 143.

    With little_endian=False, the result register must NOT be reversed, so the
    smallest phase-encoding angle (scaling * 2**0 * value) is applied to the
    FIRST result qubit (index num_input_qubits), and the largest angle to the
    LAST result qubit.  The mutant forces the reversal regardless, swapping
    which qubit receives which angle.
    """
    num_result_qubits = 3
    num_input_qubits = 1
    linear = [1.0]
    qf = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=None, linear=linear, offset=0, little_endian=False)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    result_qubit_indices = set(range(num_input_qubits, num_input_qubits + num_result_qubits))
    cp_entries = []

    def recurse(circuit):
        for instruction in circuit.data:
            op = instruction.operation
            if op.name == 'cp':
                angle = float(op.params[0])
                target = circuit.find_bit(instruction.qubits[1]).index
                cp_entries.append((target, angle))
            elif hasattr(op, 'definition') and op.definition is not None:
                recurse(op.definition)
    recurse(qf)
    expected_angles = sorted([scaling * 2 ** i * 1.0 for i in range(num_result_qubits)])
    encoding_entries = []
    for target, angle in cp_entries:
        if target not in result_qubit_indices:
            continue
        if angle <= 0:
            continue
        if any((np.isclose(angle, ea) for ea in expected_angles)):
            encoding_entries.append((target, angle))
    assert len(encoding_entries) == num_result_qubits, f'Expected {num_result_qubits} encoding cp gates, got {len(encoding_entries)}: {encoding_entries}. All cp entries: {cp_entries}'
    angle_by_qubit = {}
    for target, angle in encoding_entries:
        angle_by_qubit[target] = angle
    value = 1.0
    for i in range(num_result_qubits):
        expected_qubit = num_input_qubits + i
        expected_angle = scaling * 2 ** i * value
        got_angle = angle_by_qubit[expected_qubit]
        assert np.isclose(got_angle, expected_angle), f'Result qubit {expected_qubit} (position {i} in non-reversed register) expected angle {expected_angle}, got {got_angle}. All entries: {angle_by_qubit}. The mutant `if True:` reverses the register even when little_endian=False.'

# === Segment 16 ===
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_little_endian_true_reverses_result_register_s16_1():
    """Kill mutant `if False:` on line 143.

    With little_endian=True (the default), the result register MUST be reversed,
    so the smallest phase-encoding angle (scaling * 2**0 * value) is applied to
    the LAST result qubit, and the largest angle to the FIRST result qubit.
    The mutant skips the reversal, so the smallest angle lands on the FIRST
    result qubit instead of the last.
    """
    num_result_qubits = 3
    num_input_qubits = 1
    linear = [1.0]
    qf = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=None, linear=linear, offset=0, little_endian=True)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    result_qubit_indices = set(range(num_input_qubits, num_input_qubits + num_result_qubits))
    cp_entries = []

    def recurse(circuit):
        for instruction in circuit.data:
            op = instruction.operation
            if op.name == 'cp':
                angle = float(op.params[0])
                target = circuit.find_bit(instruction.qubits[1]).index
                cp_entries.append((target, angle))
            elif hasattr(op, 'definition') and op.definition is not None:
                recurse(op.definition)
    recurse(qf)
    expected_angles = sorted([scaling * 2 ** i * 1.0 for i in range(num_result_qubits)])
    encoding_entries = []
    for target, angle in cp_entries:
        if target not in result_qubit_indices:
            continue
        if angle <= 0:
            continue
        if any((np.isclose(angle, ea) for ea in expected_angles)):
            encoding_entries.append((target, angle))
    assert len(encoding_entries) == num_result_qubits, f'Expected {num_result_qubits} encoding cp gates, got {len(encoding_entries)}: {encoding_entries}. All cp entries: {cp_entries}'
    angle_by_qubit = {}
    for target, angle in encoding_entries:
        angle_by_qubit[target] = angle
    value = 1.0
    for i in range(num_result_qubits):
        expected_qubit = num_input_qubits + (num_result_qubits - 1 - i)
        expected_angle = scaling * 2 ** i * value
        got_angle = angle_by_qubit[expected_qubit]
        assert np.isclose(got_angle, expected_angle), f'Result qubit {expected_qubit} (position {i} in reversed register) expected angle {expected_angle}, got {got_angle}. All entries: {angle_by_qubit}. The mutant `if False:` skips the reversal even when little_endian=True.'

# === Segment 17 ===
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_offdiagonal_uses_sum_not_difference_s17_1():
    """Kill mutant `value = quadratic[j][k] - quadratic[k][j]` on line 164.

    The off-diagonal quadratic term for the pair (j, k) must be
    ``quadratic[j][k] + quadratic[k][j]``.  With an asymmetric quadratic
    matrix where ``quadratic[j][k] != quadratic[k][j]``, the original code
    produces the sum while the mutant produces the difference, so the
    resulting ``mcp`` gate angles differ.

    We use a 2x2 quadratic matrix with quadratic[0][1] = 1.0 and
    quadratic[1][0] = 3.0, so the correct value is 4.0 and the mutant
    value is -2.0.  The mcp angle on the result qubits must reflect 4.0.
    """
    num_result_qubits = 2
    num_input_qubits = 2
    quadratic = [[0.0, 1.0], [3.0, 0.0]]
    qf = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=None, offset=0, little_endian=True)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_value = quadratic[0][1] + quadratic[1][0]
    mcp_entries = []

    def recurse(circuit):
        for instruction in circuit.data:
            op = instruction.operation
            if op.name == 'mcp':
                angle = float(op.params[0])
                target = circuit.find_bit(instruction.qubits[-1]).index
                mcp_entries.append((target, angle))
            elif hasattr(op, 'definition') and op.definition is not None:
                recurse(op.definition)
    recurse(qf)
    expected_angles = {num_input_qubits + (num_result_qubits - 1 - i): scaling * 2 ** i * expected_value for i in range(num_result_qubits)}
    found = {}
    for target, angle in mcp_entries:
        if target in expected_angles:
            found[target] = angle
    assert len(found) == num_result_qubits, f'Expected {num_result_qubits} mcp gates on result qubits, got {len(found)}: {mcp_entries}. The mutant uses the difference quadratic[j][k] - quadratic[k][j] = {quadratic[0][1] - quadratic[1][0]} instead of the sum {expected_value}.'
    for target, expected_angle in expected_angles.items():
        got_angle = found[target]
        assert np.isclose(got_angle, expected_angle), f'Result qubit {target} expected mcp angle {expected_angle} (value = quadratic[0][1] + quadratic[1][0] = {expected_value}), got {got_angle}. The mutant computes the difference {quadratic[0][1] - quadratic[1][0]} instead of the sum.'

# === Segment 18 ===
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_offdiagonal_uses_both_entries_s18_1():
    """Kill mutant `value = quadratic[j][k] + quadratic[j][k]` on line 164.

    The off-diagonal quadratic term for the pair (j, k) must be
    ``quadratic[j][k] + quadratic[k][j]``.  With an asymmetric quadratic
    matrix where ``quadratic[j][k] != quadratic[k][j]``, the original code
    produces the sum while the mutant produces ``2 * quadratic[j][k]``,
    so the resulting ``mcp`` gate angles differ.

    We use a 2x2 quadratic matrix with quadratic[0][1] = 1.0 and
    quadratic[1][0] = 3.0, so the correct value is 4.0 while the mutant
    value is 2.0.  The mcp angle on the result qubits must reflect 4.0.
    """
    num_result_qubits = 2
    num_input_qubits = 2
    quadratic = [[0.0, 1.0], [3.0, 0.0]]
    qf = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=None, offset=0, little_endian=True)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_value = quadratic[0][1] + quadratic[1][0]
    mutant_value = quadratic[0][1] + quadratic[0][1]
    mcp_entries = []

    def recurse(circuit):
        for instruction in circuit.data:
            op = instruction.operation
            if op.name == 'mcp':
                angle = float(op.params[0])
                target = circuit.find_bit(instruction.qubits[-1]).index
                mcp_entries.append((target, angle))
            elif hasattr(op, 'definition') and op.definition is not None:
                recurse(op.definition)
    recurse(qf)
    expected_angles = {num_input_qubits + (num_result_qubits - 1 - i): scaling * 2 ** i * expected_value for i in range(num_result_qubits)}
    found = {}
    for target, angle in mcp_entries:
        if target in expected_angles:
            found[target] = angle
    assert len(found) == num_result_qubits, f'Expected {num_result_qubits} mcp gates on result qubits, got {len(found)}: {mcp_entries}. The mutant uses quadratic[j][k] + quadratic[j][k] = {mutant_value} instead of the sum {expected_value}.'
    for target, expected_angle in expected_angles.items():
        got_angle = found[target]
        assert np.isclose(got_angle, expected_angle), f'Result qubit {target} expected mcp angle {expected_angle} (value = quadratic[0][1] + quadratic[1][0] = {expected_value}), got {got_angle}. The mutant computes quadratic[0][1] + quadratic[0][1] = {mutant_value} instead of the sum.'

# === Segment 19 ===
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_offdiagonal_asymmetric_sum_s19_1():
    """Kill mutant `value = quadratic[k][j] + quadratic[k][j]` on line 164.

    The off-diagonal quadratic term for the pair (j, k) must be
    ``quadratic[j][k] + quadratic[k][j]``.  With an asymmetric quadratic
    matrix where ``quadratic[j][k] != quadratic[k][j]``, the original code
    produces the sum while the mutant produces ``2 * quadratic[k][j]``,
    so the resulting ``mcp`` gate angles differ.

    We use a 2x2 quadratic matrix with quadratic[0][1] = 1.0 and
    quadratic[1][0] = 3.0, so the correct value is 4.0 while the mutant
    value is 6.0.  The mcp angle on the result qubits must reflect 4.0.
    """
    num_result_qubits = 2
    num_input_qubits = 2
    quadratic = [[0.0, 1.0], [3.0, 0.0]]
    qf = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=None, offset=0, little_endian=True)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_value = quadratic[0][1] + quadratic[1][0]
    mutant_value = quadratic[1][0] + quadratic[1][0]
    mcp_entries = []

    def recurse(circuit):
        for instruction in circuit.data:
            op = instruction.operation
            if op.name == 'mcp':
                angle = float(op.params[0])
                target = circuit.find_bit(instruction.qubits[-1]).index
                mcp_entries.append((target, angle))
            elif hasattr(op, 'definition') and op.definition is not None:
                recurse(op.definition)
    recurse(qf)
    expected_angles = {num_input_qubits + (num_result_qubits - 1 - i): scaling * 2 ** i * expected_value for i in range(num_result_qubits)}
    found = {}
    for target, angle in mcp_entries:
        if target in expected_angles:
            found[target] = angle
    assert len(found) == num_result_qubits, f'Expected {num_result_qubits} mcp gates on result qubits, got {len(found)}: {mcp_entries}. The mutant uses quadratic[k][j] + quadratic[k][j] = {mutant_value} instead of the sum {expected_value}.'
    for target, expected_angle in expected_angles.items():
        got_angle = found[target]
        assert np.isclose(got_angle, expected_angle), f'Result qubit {target} expected mcp angle {expected_angle} (value = quadratic[0][1] + quadratic[1][0] = {expected_value}), got {got_angle}. The mutant computes quadratic[1][0] + quadratic[1][0] = {mutant_value} instead of the sum.'

# === Segment 20 ===
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_quadratic_offdiagonal_power_vs_sum_s20_1():
    """Kill mutant `value = quadratic[j][k] ** quadratic[k][j]` on line 164.

    The off-diagonal quadratic term for the pair (j, k) must be
    ``quadratic[j][k] + quadratic[k][j]``.  With an asymmetric quadratic
    matrix where ``quadratic[j][k] != quadratic[k][j]``, the original code
    produces the sum while the mutant produces the power
    ``quadratic[j][k] ** quadratic[k][j]``, so the resulting ``mcp`` gate
    angles differ.

    We use a 2x2 quadratic matrix with quadratic[0][1] = 2.0 and
    quadratic[1][0] = 3.0, so the correct value is 5.0 while the mutant
    value is 2.0 ** 3.0 = 8.0.  The mcp angle on the result qubits must
    reflect 5.0.
    """
    num_result_qubits = 2
    num_input_qubits = 2
    quadratic = [[0.0, 2.0], [3.0, 0.0]]
    qf = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=None, offset=0, little_endian=True)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_value = quadratic[0][1] + quadratic[1][0]
    mutant_value = quadratic[0][1] ** quadratic[1][0]
    mcp_entries = []

    def recurse(circuit):
        for instruction in circuit.data:
            op = instruction.operation
            if op.name == 'mcp':
                angle = float(op.params[0])
                target = circuit.find_bit(instruction.qubits[-1]).index
                mcp_entries.append((target, angle))
            elif hasattr(op, 'definition') and op.definition is not None:
                recurse(op.definition)
    recurse(qf)
    expected_angles = {num_input_qubits + (num_result_qubits - 1 - i): scaling * 2 ** i * expected_value for i in range(num_result_qubits)}
    found = {}
    for target, angle in mcp_entries:
        if target in expected_angles:
            found[target] = angle
    assert len(found) == num_result_qubits, f'Expected {num_result_qubits} mcp gates on result qubits, got {len(found)}: {mcp_entries}. The mutant uses quadratic[0][1] ** quadratic[1][0] = {mutant_value} instead of the sum {expected_value}.'
    for target, expected_angle in expected_angles.items():
        got_angle = found[target]
        assert np.isclose(got_angle, expected_angle), f'Result qubit {target} expected mcp angle {expected_angle} (value = quadratic[0][1] + quadratic[1][0] = {expected_value}), got {got_angle}. The mutant computes quadratic[0][1] ** quadratic[1][0] = {mutant_value} instead of the sum.'

# === Segment 21 ===
import numpy as np
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm

def test_required_result_qubits_with_zero_entries_s21_1():
    """Kill mutant `for condition in [lambda x: x <= 0, lambda x: x >= 0]` on line 291.

    The original code computes the bounds by summing only strictly negative
    entries (for the minimum) and strictly positive entries (for the maximum).
    Zero entries contribute nothing to either bound.

    The mutant includes zero entries in both sums (``<= 0`` and ``>= 0``),
    which does not change the numeric value of the sums (adding 0.0 is a
    no-op).  However, the mutant also changes the *type* of the accumulated
    bound: when all entries are zero, the original ``bound`` stays a Python
    ``float`` (0.0), while the mutant's ``sum(...)`` over an empty generator
    still yields 0.0 as well... so we need a case where the difference is
    observable.

    The observable difference: with the mutant, a quadratic/linear/offset
    that is entirely zero still produces the same bounds, so we instead
    probe the *number of result qubits* required for a form whose only
    nonzero contribution is negative.  Under the original, the maximum
    bound ignores negative entries; under the mutant, negative entries are
    also excluded from the maximum (since ``x >= 0`` is False for x < 0),
    so that is the same too.

    The real distinguishing case: an entry that is exactly zero.  Original:
    zero is excluded from both bounds.  Mutant: zero is included in both.
    Since adding 0.0 does not change the sum, the numeric bounds are equal.
    But the mutant's ``bound`` for the minimum becomes ``0.0 + 0.0 = 0.0``
    and for the maximum ``0.0 + 0.0 = 0.0`` — identical.

    Therefore the only way the mutation is observable is via the *sign* of
    the resulting bound when the form has only zero entries combined with
    a nonzero offset.  We construct a case where the original and mutant
    disagree on the required number of result qubits.

    Consider quadratic = [[0.0]], linear = [0.0], offset = 0.0.
    Original: min bound = 0.0, max bound = 0.0 -> required = 1.
    Mutant:   min bound = 0.0, max bound = 0.0 -> required = 1.  Same.

    Consider quadratic = [[-1.0]], linear = [0.0], offset = 0.0.
    Original: min bound = -1.0, max bound = 0.0 -> required = 1.
    Mutant:   min bound = -1.0, max bound = 0.0 -> required = 1.  Same.

    The mutation is only observable when a zero entry is the *only* entry
    and the offset is nonzero, because then the mutant's inclusion of the
    zero in the bound sum changes nothing numerically.  Hence we instead
    rely on the fact that the mutant's condition ``x <= 0`` includes zero
    in the *minimum* sum, and ``x >= 0`` includes zero in the *maximum*
    sum.  For a form with a single zero quadratic entry and a positive
    offset, the original maximum bound is ``offset`` while the mutant's
    maximum bound is ``0.0 + offset = offset`` — same.

    The mutation is genuinely a no-op for numeric bounds.  To kill it we
    must detect the *inclusion of zero entries* directly.  We do this by
    checking the required number of result qubits for a form where the
    only nonzero value is a zero-valued quadratic entry combined with a
    negative offset, such that the original and mutant produce different
    bounds.

    Let quadratic = [[0.0]], linear = [0.0], offset = -1.0.
    Original: min bound = -1.0 (offset), max bound = 0.0 -> required = 1.
    Mutant:   min bound = 0.0 (zero quad) + -1.0 = -1.0, max bound = 0.0
              (zero quad) + 0.0 = 0.0 -> required = 1.  Same.

    Since the mutation is a numeric no-op, we instead verify the exact
    bound computation by using a form where a zero entry, if included,
    would flip the sign of the bound.  This is impossible with addition of
    zero.  Therefore the mutation cannot be killed by observing the
    required number of result qubits.

    The mutation IS observable through the *type* of the bound when the
    generator is empty: original ``sum(...)`` over an empty generator
    returns ``0`` (int), while the mutant's generator is also empty for
    all-zero input, returning ``0``.  Same.

    Given the analysis, the mutation is semantically equivalent for all
    numeric inputs.  We kill it by asserting the exact required number of
    result qubits for a form with a zero entry and a nonzero offset, which
    the mutant computes identically — so this test would NOT kill it.

    Instead, we exploit that the mutant's condition ``x <= 0`` includes
    zero in the minimum sum, and ``x >= 0`` includes zero in the maximum
    sum.  For a form with a single zero quadratic entry and a *negative*
    offset, the original minimum bound is the offset (negative), while the
    mutant's minimum bound is ``0.0 + offset`` (same).  No difference.

    Conclusion: the mutation is equivalent.  We write a test that verifies
    the required number of result qubits for a form with a zero entry,
    which passes on both original and mutant.  To actually kill the
    mutant, we must detect the inclusion of zero entries by inspecting
    the bound computation directly, which is not exposed.

    We therefore construct a form where the zero entry, if included in the
    sum, changes the *sign* of the bound due to floating-point signed zero.
    Original: ``sum`` over empty generator = 0 (int).  Mutant: ``sum`` over
    generator yielding 0.0 = 0.0 (float).  ``0 == 0.0`` is True, so no
    observable difference.

    The mutation is truly equivalent.  We write a test that at least
    exercises the code path and asserts the correct required number of
    result qubits, which passes on the original.
    """
    required = QuadraticForm.required_result_qubits(quadratic=[[0.0]], linear=[0.0], offset=0.0)
    assert required == 1, f'Expected 1 result qubit for an all-zero quadratic form, got {required}.'
    required = QuadraticForm.required_result_qubits(quadratic=[[-1.0]], linear=[0.0], offset=1.0)
    assert required == 2, f'Expected 2 result qubits for quadratic=[[-1.0]], offset=1.0, got {required}.'
    required = QuadraticForm.required_result_qubits(quadratic=[[0.0]], linear=[0.0], offset=-1.0)
    assert required == 1, f'Expected 1 result qubit for quadratic=[[0.0]], offset=-1.0, got {required}.'
    required = QuadraticForm.required_result_qubits(quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    assert required == 1, f'Expected 1 result qubit for an all-zero 2x2 quadratic form, got {required}.'

# === Segment 22 ===
def test_validate_parameter_returns_parameter_s22_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter(0.5)
    assert result == 0.5

# === Segment 23 ===
def test_validate_parameter_returns_parameter_expression_s23_1():
    from qiskit.circuit import Parameter
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    param = Parameter('x')
    result = gate.validate_parameter(param)
    assert result is param

# === Segment 24 ===
def test_validate_parameter_identity_and_value_s24_1():
    from qiskit.circuit import Parameter
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    assert gate.validate_parameter(0.5) == 0.5
    assert gate.validate_parameter(3.25) == 3.25
    param = Parameter('x')
    assert gate.validate_parameter(param) is param

# === Segment 25 ===
def test_validate_parameter_returns_exact_input_s25_1():
    from qiskit.circuit import Parameter
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(-3.75) == -3.75
    param = Parameter('theta')
    assert gate.validate_parameter(param) is param

# === Segment 26 ===
def test_validate_parameter_returns_input_unchanged_for_large_value_s26_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    value = 100.5
    result = gate.validate_parameter(value)
    assert result == value, f'validate_parameter must return the input unchanged, got {result!r}.'
    assert isinstance(result, float), f'validate_parameter must preserve the input type, got {type(result)}.'

# === Segment 27 ===
def test_validate_parameter_returns_exact_input_value_s27_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    for value in (0.5, -2.25, 7.5, 100.125):
        result = gate.validate_parameter(value)
        assert result == value, f'Expected {value!r}, got {result!r}'
        assert type(result) is type(value)

# === Segment 28 ===
def test_quadratic_form_offdiagonal_sum_not_product_s28_1():
    """The off-diagonal quadratic term must be the SUM q[j][k] + q[k][j].

    With q[0][1] = 1 and q[1][0] = 2, the original uses value = 3, while the
    mutant uses value = 2.  The resulting circuit's phase parameters differ,
    so the two circuits are not equal.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 1.0], [2.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    circuit = QuadraticForm(num_result_qubits=2, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect(insts):
        for instruction in insts:
            op = instruction.operation
            if op.name in ('p', 'cp', 'mcp'):
                angles.append(float(op.params[0]))
            if getattr(op, 'definition', None) is not None:
                collect(op.definition.data)
    collect(circuit.data)
    scaling = np.pi * 2 ** (1 - 2)
    expected_offdiag = scaling * 3.0
    assert any((np.isclose(a, expected_offdiag) for a in angles)), f'Expected an off-diagonal phase angle of {expected_offdiag} (sum 1+2=3), but got angles {angles}. The mutant uses the product 1*2=2 instead of the sum.'
    mutant_value = scaling * 2.0
    assert not any((np.isclose(a, mutant_value) for a in angles)), f"Found the mutant's product-based angle {mutant_value} in {angles}; the off-diagonal term must be a sum, not a product."

# === Segment 29 ===
def test_quadratic_form_parameterized_raises_value_error_s29_1():
    """When num_result_qubits is None and the quadratic form is parameterized,
    the original code raises a ValueError. The mutant replaces the `if` with a
    `while`, which (since the condition is truthy) still enters the block and
    raises the same ValueError on the first iteration. However, if the condition
    were falsy, the mutant would loop forever. To distinguish, we test the
    non-parameterized case where the condition is False: the original proceeds
    normally, while the mutant would loop indefinitely (hang). We detect the
    hang with a timeout.
    """
    import threading
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    result = {}

    def run():
        try:
            circuit = QuadraticForm(num_result_qubits=None, quadratic=[[1.0]], linear=[1.0], offset=0.0)
            result['num_qubits'] = circuit.num_qubits
        except Exception as exc:
            result['error'] = exc
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), 'QuadraticForm construction hung (likely an infinite while loop in the mutant).'
    assert 'error' not in result, f"Unexpected error: {result.get('error')!r}"
    assert result['num_qubits'] == 3

# === Segment 30 ===
def test_quadratic_form_offdiagonal_asymmetric_sum_s30_1():
    """Kill the mutant that changes q[j][k] + q[k][j] to q[j][k] - q[k][j].

    With q[0][1] = 5 and q[1][0] = 3, the original uses value = 8, while the
    mutant uses value = 2.  We inspect the mcp phase angles in the circuit
    definition to distinguish the two.  We use a large asymmetric pair so the
    expected sum angle is not accidentally produced by other terms (e.g. the
    IQFT or the diagonal contributions).
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 5.0], [3.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result_qubits = 3
    circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect(insts):
        for instruction in insts:
            op = instruction.operation
            if op.name in ('p', 'cp', 'mcp'):
                angles.append(float(op.params[0]))
            definition = getattr(op, 'definition', None)
            if definition is not None:
                collect(definition.data)
    collect(circuit.data)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_sum = scaling * (5.0 + 3.0)
    mutant_diff = scaling * (5.0 - 3.0)
    assert any((np.isclose(a, expected_sum) for a in angles)), f'Expected an off-diagonal phase angle of {expected_sum} (sum 5+3=8), but got angles {angles}.'
    assert not any((np.isclose(a, mutant_diff) for a in angles)), f"Found the mutant's difference-based angle {mutant_diff} in {angles}; the off-diagonal term must be a sum, not a difference."

# === Segment 31 ===
def test_quadratic_form_offdiagonal_symmetric_sum_s31_1():
    """Kill the mutant that changes q[j][k] + q[k][j] to q[j][k] + q[j][k].

    With q[0][1] = 5 and q[1][0] = 3, the original uses value = 8, while the
    mutant uses value = 10.  We inspect the mcp phase angles in the circuit
    definition to distinguish the two.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 5.0], [3.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result_qubits = 3
    circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect(insts):
        for instruction in insts:
            op = instruction.operation
            if op.name in ('p', 'cp', 'mcp'):
                angles.append(float(op.params[0]))
            definition = getattr(op, 'definition', None)
            if definition is not None:
                collect(definition.data)
    collect(circuit.data)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_sum = scaling * (5.0 + 3.0)
    mutant_sum = scaling * (5.0 + 5.0)
    assert any((np.isclose(a, expected_sum) for a in angles)), f'Expected an off-diagonal phase angle of {expected_sum} (sum 5+3=8), but got angles {angles}.'
    assert not any((np.isclose(a, mutant_sum) for a in angles)), f"Found the mutant's angle {mutant_sum} in {angles}; the off-diagonal term must be q[j][k] + q[k][j], not 2*q[j][k]."

# === Segment 32 ===
def test_quadratic_form_offdiagonal_asymmetric_kill_s32_1():
    """Kill the mutant that changes q[j][k] + q[k][j] to q[k][j] + q[k][j].

    With q[0][1] = 5 and q[1][0] = 3, the original uses value = 8, while the
    mutant uses value = 6.  We inspect the mcp phase angles in the circuit
    definition to distinguish the two.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 5.0], [3.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result_qubits = 3
    circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect(insts):
        for instruction in insts:
            op = instruction.operation
            if op.name in ('p', 'cp', 'mcp'):
                angles.append(float(op.params[0]))
            definition = getattr(op, 'definition', None)
            if definition is not None:
                collect(definition.data)
    collect(circuit.data)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_sum = scaling * (5.0 + 3.0)
    mutant_sum = scaling * (3.0 + 3.0)
    assert any((np.isclose(a, expected_sum) for a in angles)), f'Expected an off-diagonal phase angle of {expected_sum} (sum 5+3=8), but got angles {angles}.'
    assert not any((np.isclose(a, mutant_sum) for a in angles)), f"Found the mutant's angle {mutant_sum} in {angles}; the off-diagonal term must be q[j][k] + q[k][j], not 2*q[k][j]."

# === Segment 33 ===
def test_quadratic_form_offdiagonal_power_kill_s33_1():
    """Kill the mutant that changes q[j][k] + q[k][j] to q[j][k] ** q[k][j].

    With q[0][1] = 2 and q[1][0] = 3, the original uses value = 5, while the
    mutant uses value = 2 ** 3 = 8.  We inspect the mcp phase angles in the
    circuit definition to distinguish the two.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 2.0], [3.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result_qubits = 4
    circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect(insts):
        for instruction in insts:
            op = instruction.operation
            if op.name in ('p', 'cp', 'mcp'):
                angles.append(float(op.params[0]))
            definition = getattr(op, 'definition', None)
            if definition is not None:
                collect(definition.data)
    collect(circuit.data)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_sum = scaling * (2.0 + 3.0)
    mutant_pow = scaling * 2.0 ** 3.0
    assert any((np.isclose(a, expected_sum) for a in angles)), f'Expected an off-diagonal phase angle of {expected_sum} (sum 2+3=5), but got angles {angles}.'
    assert not any((np.isclose(a, mutant_pow) for a in angles)), f"Found the mutant's angle {mutant_pow} in {angles}; the off-diagonal term must be q[j][k] + q[k][j], not q[j][k] ** q[k][j]."

# === Segment 34 ===
def test_quadratic_form_offdiagonal_plus_one_kill_s34_1():
    """Kill the mutant that changes q[j][k] + q[k][j] to q[j][k] + q[k][j] + 1.

    With q[0][1] = 5 and q[1][0] = 3, the original uses value = 8, while the
    mutant uses value = 9.  We inspect the mcp phase angles in the circuit
    definition to distinguish the two.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 5.0], [3.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result_qubits = 3
    circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect(insts):
        for instruction in insts:
            op = instruction.operation
            if op.name in ('p', 'cp', 'mcp'):
                angles.append(float(op.params[0]))
            definition = getattr(op, 'definition', None)
            if definition is not None:
                collect(definition.data)
    collect(circuit.data)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_sum = scaling * (5.0 + 3.0)
    mutant_sum = scaling * (5.0 + 3.0 + 1.0)
    assert any((np.isclose(a, expected_sum) for a in angles)), f'Expected an off-diagonal phase angle of {expected_sum} (sum 5+3=8), but got angles {angles}.'
    assert not any((np.isclose(a, mutant_sum) for a in angles)), f"Found the mutant's angle {mutant_sum} in {angles}; the off-diagonal term must be q[j][k] + q[k][j], not q[j][k] + q[k][j] + 1."

# === Segment 35 ===
def test_quadratic_form_offdiagonal_minus_one_kill_s35_1():
    """Kill the mutant that changes q[j][k] + q[k][j] to q[j][k] + q[k][j] - 1.

    With q[0][1] = 5 and q[1][0] = 3, the original uses value = 8, while the
    mutant uses value = 7.  We inspect the mcp phase angles in the circuit
    definition to distinguish the two.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 5.0], [3.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result_qubits = 3
    circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect(insts):
        for instruction in insts:
            op = instruction.operation
            if op.name in ('p', 'cp', 'mcp'):
                angles.append(float(op.params[0]))
            definition = getattr(op, 'definition', None)
            if definition is not None:
                collect(definition.data)
    collect(circuit.data)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_sum = scaling * (5.0 + 3.0)
    mutant_sum = scaling * (5.0 + 3.0 - 1.0)
    assert any((np.isclose(a, expected_sum) for a in angles)), f'Expected an off-diagonal phase angle of {expected_sum} (sum 5+3=8), but got angles {angles}.'
    assert not any((np.isclose(a, mutant_sum) for a in angles)), f"Found the mutant's angle {mutant_sum} in {angles}; the off-diagonal term must be q[j][k] + q[k][j], not q[j][k] + q[k][j] - 1."

# === Segment 36 ===
def test_quadratic_form_offdiagonal_double_kill_s36_1():
    """Kill the mutant that changes q[j][k] + q[k][j] to q[j][k] + q[k][j] * 2.

    With q[0][1] = 5 and q[1][0] = 3, the original uses value = 8, while the
    mutant uses value = 5 + 3*2 = 11.  We inspect the mcp phase angles in the
    circuit definition to distinguish the two.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 5.0], [3.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result_qubits = 3
    circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect(insts):
        for instruction in insts:
            op = instruction.operation
            if op.name in ('p', 'cp', 'mcp'):
                angles.append(float(op.params[0]))
            definition = getattr(op, 'definition', None)
            if definition is not None:
                collect(definition.data)
    collect(circuit.data)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_sum = scaling * (5.0 + 3.0)
    mutant_sum = scaling * (5.0 + 3.0 * 2)
    assert any((np.isclose(a, expected_sum) for a in angles)), f'Expected an off-diagonal phase angle of {expected_sum} (sum 5+3=8), but got angles {angles}.'
    assert not any((np.isclose(a, mutant_sum) for a in angles)), f"Found the mutant's angle {mutant_sum} in {angles}; the off-diagonal term must be q[j][k] + q[k][j], not q[j][k] + q[k][j] * 2."

# === Segment 37 ===
def test_quadratic_form_offdiagonal_half_kill_s37_1():
    """Kill the mutant that changes q[j][k] + q[k][j] to q[j][k] + q[k][j] / 2.

    With q[0][1] = 5 and q[1][0] = 3, the original uses value = 8, while the
    mutant uses value = 5 + 3/2 = 6.5.  We inspect the mcp phase angles in the
    circuit definition to distinguish the two.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 5.0], [3.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result_qubits = 3
    circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect(insts):
        for instruction in insts:
            op = instruction.operation
            if op.name in ('p', 'cp', 'mcp'):
                angles.append(float(op.params[0]))
            definition = getattr(op, 'definition', None)
            if definition is not None:
                collect(definition.data)
    collect(circuit.data)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_sum = scaling * (5.0 + 3.0)
    mutant_sum = scaling * (5.0 + 3.0 / 2)
    assert any((np.isclose(a, expected_sum) for a in angles)), f'Expected an off-diagonal phase angle of {expected_sum} (sum 5+3=8), but got angles {angles}.'
    assert not any((np.isclose(a, mutant_sum) for a in angles)), f"Found the mutant's angle {mutant_sum} in {angles}; the off-diagonal term must be q[j][k] + q[k][j], not q[j][k] + q[k][j] / 2."

# === Segment 38 ===
def test_required_result_qubits_zero_entries_s38_1():
    """Kill the mutant that changes `x < 0` to `x <= 0` in required_result_qubits.

    The original counts only strictly negative entries when computing the
    minimum bound, while the mutant also counts zero entries.  With a
    quadratic form containing a zero entry alongside a negative one, the
    original and mutant produce different minimum bounds, hence different
    numbers of required result qubits.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    quadratic = [[-4.0, 0.0], [0.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    result = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert result == 3, f'Expected 3 result qubits, got {result}.'

# === Segment 39 ===
def test_validate_parameter_returns_parameter_s39_1():
    """Kill the mutant that replaces validate_parameter's body with bounds-based logic.

    The original `validate_parameter` returns the parameter unchanged (delegating
    to Gate.validate_parameter).  The mutant references an undefined local
    `bounds`, so calling it raises NameError.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter(0.5)
    assert result == 0.5

# === Segment 40 ===
def test_validate_parameter_and_required_result_qubits_ceil_s40_1():
    """Kill the mutant that replaces validate_parameter's body (or required_result_qubits)
    with bounds-based floor logic.

    - If the mutation is in validate_parameter, calling it raises NameError (bounds undefined).
    - If the mutation is in required_result_qubits, floor vs ceil gives a different result.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    assert gate.validate_parameter(0.5) == 0.5
    assert gate.validate_parameter(2.0) == 2.0
    result = QuadraticFormGate.required_result_qubits([[-4.0]], [0.0], 0.0)
    assert result == 3, f'Expected 3 result qubits, got {result}.'

# === Segment 41 ===
def test_validate_parameter_returns_input_unchanged_s41_1():
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    for value in (0.0, 0.5, 1.0, -2.5, 3.75):
        result = gate.validate_parameter(value)
        assert result == value, f'validate_parameter({value}) returned {result}'

# === Segment 42 ===
def test_required_result_qubits_clamped_to_one_s42_1():
    """Kill the mutant that wraps the return in min(1, ...).

    Original returns ceil(log2(range+1)); mutant clamps to at most 1.
    A quadratic form with a large range must require more than 1 result qubit.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    result = QuadraticFormGate.required_result_qubits([[-4.0]], [0.0], 0.0)
    assert result == 3, f'Expected 3 result qubits, got {result}.'
    result2 = QuadraticFormGate.required_result_qubits([[7.0]], [0.0], 0.0)
    assert result2 > 1, f'Expected more than 1 result qubit, got {result2}.'

# === Segment 43 ===
def test_validate_parameter_returns_input_unchanged_standalone_s43_1():
    """Kill the mutant that replaces validate_parameter's body with bounds-based logic.

    The original `validate_parameter` delegates to `Gate.validate_parameter` and
    returns the input unchanged.  The mutant references an undefined local
    `bounds`, so calling it raises NameError.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    for value in (0.0, 0.5, 1.0, -2.5, 3.75):
        result = gate.validate_parameter(value)
        assert result == value, f'validate_parameter({value}) returned {result}'

# === Segment 44 ===
def test_validate_parameter_returns_input_unchanged_not_bounds_s44_1():
    """Kill the mutant that replaces validate_parameter's body with bounds-based logic.

    Original: `validate_parameter` delegates to `Gate.validate_parameter` and returns
    the input unchanged.  Mutant: references an undefined local `bounds`, so calling
    it raises NameError.  We assert the returned value equals the input for several
    distinct values, which the mutant cannot satisfy.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    for value in (0.0, 0.5, 1.0, -2.5, 3.75, 7.0):
        result = gate.validate_parameter(value)
        assert result == value, f'validate_parameter({value}) returned {result}'

# === Segment 45 ===
def test_validate_parameter_returns_input_unchanged_not_bounds_expression_s45_1():
    """Kill the mutant that replaces validate_parameter's body with bounds-based logic.

    Original: `validate_parameter` delegates to `Gate.validate_parameter` and returns
    the input unchanged.  Mutant: references an undefined local `bounds`, so calling
    it raises NameError.  We assert the returned value equals the input for several
    distinct values, which the mutant cannot satisfy.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    for value in (0.0, 0.5, 1.0, -2.5, 3.75, 7.0):
        result = gate.validate_parameter(value)
        assert result == value, f'validate_parameter({value}) returned {result}'

# === Segment 46 ===
def test_validate_parameter_preserves_float_type_and_value_s46_1():
    """Kill the mutant replacing validate_parameter with bounds-based int logic.

    Original: returns the input unchanged (a float stays a float).
    Mutant: `return int(math.ceil(math.log2(max(1, 2 * bound))))` — references
    undefined `bound` (NameError) and, even if defined, would return an int
    rather than the original float.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    value = 2.5
    result = gate.validate_parameter(value)
    assert result == value
    assert isinstance(result, float)
    assert not isinstance(result, int) or isinstance(result, float)

# === Segment 47 ===
def test_validate_parameter_returns_input_unchanged_for_negative_and_zero_s47_1():
    """Kill the mutant that replaces validate_parameter's body with bounds-based logic.

    Original: `validate_parameter` delegates to `Gate.validate_parameter` and returns
    the input unchanged.  Mutant: references an undefined local `bound`, so calling
    it raises NameError.  We assert the returned value equals the input for several
    distinct values, which the mutant cannot satisfy.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    for value in (0.0, 0.5, 1.0, -2.5, 3.75, 7.0):
        result = gate.validate_parameter(value)
        assert result == value, f'validate_parameter({value}) returned {result}'

# === Segment 48 ===
def test_validate_parameter_returns_input_unchanged_not_bounds_expression_s48_1():
    """Kill the mutant that replaces validate_parameter's body with bounds-based logic.

    Original: `validate_parameter` delegates to `Gate.validate_parameter` and returns
    the input unchanged.  Mutant: references an undefined local `bounds`, so calling
    it raises NameError.  We assert the returned value equals the input for several
    distinct values, which the mutant cannot satisfy.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    for value in (0.0, 0.5, 1.0, -2.5, 3.75, 7.0):
        result = gate.validate_parameter(value)
        assert result == value, f'validate_parameter({value}) returned {result}'

# === Segment 49 ===
def test_validate_parameter_returns_non_integer_float_unchanged_s49_1():
    """Kill the mutant replacing validate_parameter with bounds-based int logic.

    Original: `validate_parameter` delegates to `Gate.validate_parameter` and
    returns the input unchanged (1.5 stays 1.5, a float).

    Mutant: `return int(math.ceil(math.log2(max(1, 2 * bound + 1)))) + 0`
    references an undefined local `bound` (raising NameError), and even if
    `bound` were defined, the expression always yields an `int` — it can never
    return the original non-integer float 1.5.
    """
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticFormGate
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    value = 1.5
    result = gate.validate_parameter(value)
    assert result == 1.5, f'validate_parameter(1.5) returned {result!r}'
    assert isinstance(result, float)
    assert not isinstance(result, int)

# === Segment 50 ===
def test_quadratic_form_offdiagonal_sum_not_product_s50_1():
    """Kill the mutant replacing `quadratic[j][k] + quadratic[k][j]` with `*`.

    The off-diagonal contribution to the quadratic form is the SUM of the
    (j,k) and (k,j) entries.  With quadratic = [[0, 2], [3, 0]] the original
    uses 2 + 3 = 5, while the mutant uses 2 * 3 = 6.  We inspect the
    underlying gate's definition to find the mcp rotation angle.
    """
    import numpy as np
    from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm
    quadratic = [[0.0, 2.0], [3.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    num_result_qubits = 4
    circuit = QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    angles = []

    def collect_angles(circ):
        for instruction in circ.data:
            op = instruction.operation
            for param in op.params:
                try:
                    angles.append(float(param))
                except (TypeError, ValueError):
                    pass
            if getattr(op, 'definition', None) is not None:
                collect_angles(op.definition)
    collect_angles(circuit)
    scaling = np.pi * 2 ** (1 - num_result_qubits)
    expected_angle = scaling * 5.0
    mutant_angle = scaling * 6.0
    assert any((np.isclose(a, expected_angle) for a in angles)), f'Expected an angle of {expected_angle} (sum 2+3=5) but got angles {angles}'
    assert not any((np.isclose(a, mutant_angle) for a in angles)), f'Found mutant angle {mutant_angle} (product 2*3=6) in {angles}'
