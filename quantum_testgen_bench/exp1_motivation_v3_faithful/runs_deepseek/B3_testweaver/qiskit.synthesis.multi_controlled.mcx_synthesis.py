# === Segment 0 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_kg24

def _count_gate(qc, name):
    return sum((1 for inst in qc.data if inst.operation.name == name))

def test_synth_mcx_1_clean_kg24_negative_raises_s0_1():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_kg24(-1)

def test_synth_mcx_1_clean_kg24_zero_controls_s0_2():
    qc = synth_mcx_1_clean_kg24(0)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    assert _count_gate(qc, 'x') == 1

def test_synth_mcx_1_clean_kg24_one_control_s0_3():
    qc = synth_mcx_1_clean_kg24(1)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    assert _count_gate(qc, 'cx') == 1

def test_synth_mcx_1_clean_kg24_two_controls_s0_4():
    qc = synth_mcx_1_clean_kg24(2)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    assert _count_gate(qc, 'ccx') == 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5, 6])
def test_synth_mcx_1_clean_kg24_three_or_more_controls_s0_5(num_ctrl):
    qc = synth_mcx_1_clean_kg24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 2
    assert len(qc.data) > 0
    for inst in qc.data:
        assert inst.operation.name not in ('measure', 'reset')

# === Segment 1 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_dirty_kg24

def _count_gates(circuit, name):
    return sum((1 for instr in circuit.data if instr.operation.name == name))

def test_synth_mcx_1_dirty_kg24_negative_raises_s1_1():
    with pytest.raises(QiskitError):
        synth_mcx_1_dirty_kg24(-1)

def test_synth_mcx_1_dirty_kg24_special_cases_s1_2():
    circ0 = synth_mcx_1_dirty_kg24(0)
    assert isinstance(circ0, QuantumCircuit)
    assert circ0.num_qubits == 1
    assert _count_gates(circ0, 'x') == 1
    circ1 = synth_mcx_1_dirty_kg24(1)
    assert circ1.num_qubits == 2
    assert _count_gates(circ1, 'cx') == 1
    circ2 = synth_mcx_1_dirty_kg24(2)
    assert circ2.num_qubits == 3
    assert _count_gates(circ2, 'ccx') == 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5, 6, 7])
def test_synth_mcx_1_dirty_kg24_general_s1_3(num_ctrl):
    circ = synth_mcx_1_dirty_kg24(num_ctrl)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == num_ctrl + 2
    from qiskit.quantum_info import Operator
    ref = QuantumCircuit(num_ctrl + 2)
    ref.mcx(list(range(num_ctrl)), num_ctrl)
    op_circ = Operator(circ)
    op_ref = Operator(ref)
    assert op_circ.equiv(op_ref)

def test_synth_mcx_1_dirty_kg24_gate_counts_s1_4():
    for k in [3, 4, 5]:
        circ = synth_mcx_1_dirty_kg24(k)
        n_toffoli = _count_gates(circ, 'ccx')
        n_cx = _count_gates(circ, 'cx')
        assert n_toffoli + n_cx > 0
        assert n_toffoli <= 4 * k - 8 or n_cx <= 12 * k - 18

# === Segment 2 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_clean_kg24

def test_synth_mcx_2_clean_kg24_negative_raises_s2_1():
    with pytest.raises(QiskitError):
        synth_mcx_2_clean_kg24(-1)

def test_synth_mcx_2_clean_kg24_special_cases_s2_2():
    qc0 = synth_mcx_2_clean_kg24(0)
    assert isinstance(qc0, QuantumCircuit)
    assert qc0.num_qubits == 1
    assert qc0.count_ops().get('x', 0) == 1
    qc1 = synth_mcx_2_clean_kg24(1)
    assert isinstance(qc1, QuantumCircuit)
    assert qc1.num_qubits == 2
    assert qc1.count_ops().get('cx', 0) == 1
    qc2 = synth_mcx_2_clean_kg24(2)
    assert isinstance(qc2, QuantumCircuit)
    assert qc2.num_qubits == 3
    assert qc2.count_ops().get('ccx', 0) == 1

def test_synth_mcx_2_clean_kg24_general_case_s2_3():
    for k in (3, 4, 5, 8):
        qc = synth_mcx_2_clean_kg24(k)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == k + 3
        assert qc.size() > 0
        ops = qc.count_ops()
        assert 'measure' not in ops
        assert 'reset' not in ops

# === Segment 3 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import QuantumRegister
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import _build_logn_depth_ccx_ladder

def test_basic_two_controls_s3_1():
    """Test with two control qubits (minimum for a ladder)."""
    qc, final_ctrls = _build_logn_depth_ccx_ladder(ancilla_idx=2, ctrls=[0, 1])
    assert isinstance(qc, QuantumCircuit)
    assert isinstance(final_ctrls, list)
    assert 2 not in final_ctrls
    assert len(final_ctrls) == 0

def test_three_controls_s3_2():
    """Test with three control qubits."""
    qc, final_ctrls = _build_logn_depth_ccx_ladder(ancilla_idx=3, ctrls=[0, 1, 2])
    assert isinstance(qc, QuantumCircuit)
    assert isinstance(final_ctrls, list)
    assert 3 not in final_ctrls
    assert set(final_ctrls).issubset({0, 1, 2})

def test_four_controls_s3_3():
    """Test with four control qubits."""
    qc, final_ctrls = _build_logn_depth_ccx_ladder(ancilla_idx=4, ctrls=[0, 1, 2, 3])
    assert isinstance(qc, QuantumCircuit)
    assert isinstance(final_ctrls, list)
    assert 4 not in final_ctrls
    assert set(final_ctrls).issubset({0, 1, 2, 3})

def test_skip_cond_clean_s3_4():
    """Test with skip_cond_clean=True."""
    qc_skip, final_ctrls_skip = _build_logn_depth_ccx_ladder(ancilla_idx=3, ctrls=[0, 1, 2], skip_cond_clean=True)
    qc_no_skip, final_ctrls_no_skip = _build_logn_depth_ccx_ladder(ancilla_idx=3, ctrls=[0, 1, 2], skip_cond_clean=False)
    assert isinstance(qc_skip, QuantumCircuit)
    assert isinstance(qc_no_skip, QuantumCircuit)
    assert qc_skip.size() <= qc_no_skip.size()

def test_ancilla_not_in_final_ctrls_s3_5():
    """Ensure the ancilla index is never in final_ctrls."""
    for n in range(2, 8):
        ancilla_idx = n
        ctrls = list(range(n))
        qc, final_ctrls = _build_logn_depth_ccx_ladder(ancilla_idx=ancilla_idx, ctrls=ctrls)
        assert ancilla_idx not in final_ctrls

def test_final_ctrls_sorted_s3_6():
    """Ensure final_ctrls is sorted."""
    qc, final_ctrls = _build_logn_depth_ccx_ladder(ancilla_idx=5, ctrls=[3, 1, 4, 0, 2])
    assert final_ctrls == sorted(final_ctrls)

def test_circuit_qubit_count_s3_7():
    """The circuit should have len(ctrls) + 1 qubits."""
    for n in range(2, 6):
        ctrls = list(range(n))
        qc, _ = _build_logn_depth_ccx_ladder(ancilla_idx=n, ctrls=ctrls)
        assert qc.num_qubits == n + 1

def test_single_control_s3_8():
    """Test with a single control qubit (edge case)."""
    qc, final_ctrls = _build_logn_depth_ccx_ladder(ancilla_idx=1, ctrls=[0])
    assert isinstance(qc, QuantumCircuit)
    assert isinstance(final_ctrls, list)
    assert final_ctrls == []

# === Segment 4 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_clean_m15

def test_synth_mcx_n_clean_m15_negative_num_ctrl_qubits_s4_1():
    """Test that synth_mcx_n_clean_m15 raises QiskitError for negative num_ctrl_qubits.

    This test directly exercises the first executable line of
    ``synth_mcx_n_clean_m15`` (line 118: ``if num_ctrl_qubits < 0:``) by
    passing a negative control-qubit count.  Existing tests only exercise
    the function through higher-level entry points that always supply
    non-negative values, so this branch was never reached.
    """
    with pytest.raises(QiskitError):
        synth_mcx_n_clean_m15(-1)
    with pytest.raises(QiskitError):
        synth_mcx_n_clean_m15(-10)

# === Segment 5 ===
import pytest
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95
from qiskit.circuit import QuantumCircuit

def test_synth_mcx_1_clean_b95_reaches_line_180_s5_1():
    """
    Test that synth_mcx_1_clean_b95 reaches the `if num_ctrl_qubits <= 2:` check.

    The existing tests only exercise the negative-input error path (which raises
    at line 176-178), so line 180 is never executed.  Passing a non-negative
    integer bypasses the QiskitError and reaches the target line.
    """
    result0 = synth_mcx_1_clean_b95(0)
    assert isinstance(result0, QuantumCircuit)
    result1 = synth_mcx_1_clean_b95(1)
    assert isinstance(result1, QuantumCircuit)
    result2 = synth_mcx_1_clean_b95(2)
    assert isinstance(result2, QuantumCircuit)

def test_synth_mcx_1_clean_b95_negative_raises_before_line_180_s5_2():
    """
    Sanity check: negative input raises QiskitError before line 180 is reached.
    This documents the complementary path and confirms the target line is only
    reachable with non-negative inputs.
    """
    from qiskit.exceptions import QiskitError
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-1)

# === Segment 6 ===
import pytest
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_gray_code

def test_synth_mcx_gray_code_reaches_definition_loop_s6_1():
    """Test synth_mcx_gray_code for num_ctrl_qubits > 2.

    This exercises the code path that reaches the definition loop at line 256,
    which is only executed when num_ctrl_qubits > 2 (values 0, 1, 2 return early
    via _synth_mcx_special_cases, and negative values raise QiskitError).
    """
    for num_ctrl_qubits in [3, 4, 5]:
        qc = synth_mcx_gray_code(num_ctrl_qubits)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == num_ctrl_qubits + 1
        assert qc.size() > 0
        first_instruction = qc.data[0]
        assert first_instruction.operation.name == 'h'
        assert first_instruction.qubits[0] == qc.qubits[-1]
        gate_names = {instr.operation.name for instr in qc.data}
        assert 'cu1' in gate_names

# === Segment 7 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_dirty_i15

def test_synth_mcx_n_dirty_i15_negative_num_ctrl_qubits_s7_1():
    """Calling synth_mcx_n_dirty_i15 with a negative number of control qubits
    must raise a QiskitError (reaches the guard at line 65)."""
    with pytest.raises(QiskitError) as exc_info:
        synth_mcx_n_dirty_i15(-1)
    assert 'negative number of control qubits' in str(exc_info.value)
    with pytest.raises(QiskitError):
        synth_mcx_n_dirty_i15(-5, relative_phase=True, action_only=True)

# === Segment 8 ===
import pytest
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_clean_m15
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_synth_mcx_n_clean_m15_reaches_line_127_s8_1():
    """Test that synth_mcx_n_clean_m15 reaches the QuantumRegister creation line
    (line 127) for num_ctrl_qubits > 2.

    The function has two early exits before line 127:
      - line 118-121: raises QiskitError for num_ctrl_qubits < 0
      - line 123-124: returns _synth_mcx_special_cases(num_ctrl_qubits) for num_ctrl_qubits <= 2

    Therefore, the smallest value that reaches line 127 is num_ctrl_qubits = 3.
    """
    num_ctrl_qubits = 3
    circuit = synth_mcx_n_clean_m15(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    expected_num_qubits = 2 * num_ctrl_qubits - 1
    assert circuit.num_qubits == expected_num_qubits
    assert len(circuit.qregs) == 1
    assert circuit.qregs[0].name == 'q'
    assert circuit.qregs[0].size == expected_num_qubits
    num_ctrl_qubits = 5
    circuit = synth_mcx_n_clean_m15(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    expected_num_qubits = 2 * num_ctrl_qubits - 1
    assert circuit.num_qubits == expected_num_qubits
    assert len(circuit.qregs) == 1
    assert circuit.qregs[0].name == 'q'
    assert circuit.qregs[0].size == expected_num_qubits
    circuit_special = synth_mcx_n_clean_m15(2)
    assert isinstance(circuit_special, QuantumCircuit)
    with pytest.raises(QiskitError):
        synth_mcx_n_clean_m15(-1)

# === Segment 9 ===
import pytest
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95

def test_synth_mcx_1_clean_b95_reaches_line_191_s9_1():
    """Test that synth_mcx_1_clean_b95 reaches line 191 for num_ctrl_qubits >= 5.

    The function has early returns for:
      - num_ctrl_qubits < 0  -> raises QiskitError
      - num_ctrl_qubits <= 2 -> _synth_mcx_special_cases
      - num_ctrl_qubits == 3 -> synth_c3x
      - num_ctrl_qubits == 4 -> synth_c4x

    Therefore the smallest value that reaches the main body (line 191) is 5.
    """
    num_ctrl_qubits = 5
    qc = synth_mcx_1_clean_b95(num_ctrl_qubits)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl_qubits + 2
    assert qc.num_qubits == 7
    assert len(qc.qregs) == 1
    assert qc.qregs[0].name == 'q'
    assert qc.qregs[0].size == 7
    assert qc.size() > 0
    op = Operator(qc)
    assert op.is_unitary()

def test_synth_mcx_1_clean_b95_larger_control_count_s9_2():
    """Additional coverage: a larger control count also reaches line 191."""
    num_ctrl_qubits = 6
    qc = synth_mcx_1_clean_b95(num_ctrl_qubits)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl_qubits + 2
    assert qc.num_qubits == 8
    assert qc.qregs[0].name == 'q'
    assert qc.size() > 0
    assert Operator(qc).is_unitary()

# === Segment 10 ===
import pytest
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_synth_mcx_noaux_hp24_reaches_target_line_s10_1():
    """
    Test that synth_mcx_noaux_hp24 reaches the target line
    `circ = QuantumCircuit._from_circuit_data(synth_mcx_noaux_hp24_rs(num_ctrl_qubits))`
    by calling the function with non-negative control qubit counts.
    """
    for num_ctrl_qubits in [0, 1, 2, 3, 4, 5, 6, 7, 8]:
        circ = synth_mcx_noaux_hp24(num_ctrl_qubits)
        assert isinstance(circ, QuantumCircuit), f'Expected QuantumCircuit for num_ctrl_qubits={num_ctrl_qubits}, got {type(circ)}'
        assert circ.num_qubits == num_ctrl_qubits + 1, f'Expected {num_ctrl_qubits + 1} qubits for num_ctrl_qubits={num_ctrl_qubits}, got {circ.num_qubits}'

def test_synth_mcx_noaux_hp24_negative_raises_s10_2():
    """Test that negative control qubit counts raise QiskitError before reaching line 323."""
    with pytest.raises(QiskitError):
        synth_mcx_noaux_hp24(-1)
    with pytest.raises(QiskitError):
        synth_mcx_noaux_hp24(-10)

# === Segment 11 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_kg24

def test_synth_mcx_2_kg24_dirty_executes_line_651_s11_1():
    """
    Execute line 651: `if len(final_ctrls) == 1:` inside the
    `if not clean:` branch of `synth_mcx_2_kg24`.

    To reach line 651 we must:
      * pass `num_ctrl_qubits > 2` (otherwise the function returns early
        via `_synth_mcx_special_cases`),
      * pass `clean=False` so the `if not clean:` block at line 645 is
        entered, which rebuilds the ladder and re-evaluates
        `len(final_ctrls) == 1` at line 651.
    """
    qc = synth_mcx_2_kg24(3, clean=False)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3 + 1 + 2
    assert qc.size() > 0
    ops = qc.count_ops()
    assert 'measure' not in ops
    assert 'reset' not in ops

# === Segment 12 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_dirty_kg24

def test_synth_mcx_2_dirty_kg24_negative_raises_s12_1():
    """Executes line 718: `if num_ctrl_qubits < 0:` in synth_mcx_2_dirty_kg24."""
    with pytest.raises(QiskitError):
        synth_mcx_2_dirty_kg24(-1)

# === Segment 13 ===
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_dirty_kg24

def test_synth_mcx_2_dirty_kg24_small_num_ctrl_qubits_s13_1():
    """Executes line 723: `if num_ctrl_qubits <= 2:` in synth_mcx_2_dirty_kg24.

    Passing num_ctrl_qubits=2 makes the earlier guard at line 718
    (`if num_ctrl_qubits < 0:`) evaluate to False, so execution falls
    through to line 723, where the condition `num_ctrl_qubits <= 2`
    evaluates to True.
    """
    circuit = synth_mcx_2_dirty_kg24(2)
    assert isinstance(circuit, QuantumCircuit)

# === Segment 14 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import _synth_mcx_special_cases

def test_synth_mcx_special_cases_invalid_raises_s14_1():
    """Line 92: _synth_mcx_special_cases should raise QiskitError for num_ctrl_qubits not in {0, 1, 2}."""
    with pytest.raises(QiskitError) as exc_info:
        _synth_mcx_special_cases(3)
    assert 'should be called with only 0, 1, or 2 controls' in str(exc_info.value)
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(-1)

# === Segment 15 ===
import pytest
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95

def test_synth_mcx_1_clean_b95_reaches_line_184_s15_1():
    """Test that synth_mcx_1_clean_b95 reaches line 184 (`return synth_c3x()`).

    Line 184 is executed when num_ctrl_qubits == 3. The provided test case
    used num_ctrl_qubits = 5 and 6, which skip the `== 3` branch and go to
    the main body (line 191). Calling with 3 flips the diverging condition
    and executes the target line.
    """
    num_ctrl_qubits = 3
    qc = synth_mcx_1_clean_b95(num_ctrl_qubits)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl_qubits + 1
    assert qc.num_qubits == 4
    assert qc.size() > 0
    op = Operator(qc)
    assert op.is_unitary()
    from qiskit.circuit.library import MCXGate
    expected = Operator(MCXGate(3))
    assert op == expected

# === Segment 16 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_gray_code

def test_synth_mcx_gray_code_negative_control_qubits_raises_s16_1():
    """Test that synth_mcx_gray_code raises QiskitError for negative num_ctrl_qubits.

    This specifically exercises line 242:
        raise QiskitError(
            "synth_mcx_gray_code cannot be called with a negative number of control qubits."
        )
    which is guarded by `if num_ctrl_qubits < 0:` on line 241.
    """
    for num_ctrl_qubits in [-1, -2, -10]:
        with pytest.raises(QiskitError) as exc_info:
            synth_mcx_gray_code(num_ctrl_qubits)
        assert 'synth_mcx_gray_code cannot be called with a negative number of control qubits.' in str(exc_info.value)

# === Segment 17 ===
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_gray_code

def test_synth_mcx_gray_code_special_cases_s17_1():
    """Test synth_mcx_gray_code for num_ctrl_qubits <= 2.

    This exercises line 247:
        `return _synth_mcx_special_cases(num_ctrl_qubits)`

    Line 247 is only reached when the guard on line 246
    (`if num_ctrl_qubits <= 2:`) evaluates to True.  The closest
    existing test uses num_ctrl_qubits in {3, 4, 5}, which makes that
    guard False and therefore never executes line 247.  Here we use
    the values 0, 1, and 2 (negative values raise QiskitError on
    line 242) so the branch is taken.
    """
    qc0 = synth_mcx_gray_code(0)
    assert isinstance(qc0, QuantumCircuit)
    assert qc0.num_qubits == 1
    qc1 = synth_mcx_gray_code(1)
    assert isinstance(qc1, QuantumCircuit)
    assert qc1.num_qubits == 2
    gate_names_1 = {instr.operation.name for instr in qc1.data}
    assert 'cx' in gate_names_1
    qc2 = synth_mcx_gray_code(2)
    assert isinstance(qc2, QuantumCircuit)
    assert qc2.num_qubits == 3
    gate_names_2 = {instr.operation.name for instr in qc2.data}
    assert 'ccx' in gate_names_2

# === Segment 18 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_v24

def test_synth_mcx_noaux_v24_negative_raises_s18_1():
    """Test that synth_mcx_noaux_v24 raises QiskitError for negative control qubits."""
    with pytest.raises(QiskitError):
        synth_mcx_noaux_v24(-1)

# === Segment 19 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import _linear_depth_ladder_ops

@pytest.mark.parametrize('num_ladder_qubits', [2, 1, 0, -1])
def test_linear_depth_ladder_ops_raises_for_less_than_three_s19_1(num_ladder_qubits):
    with pytest.raises(QiskitError, match='n_ctrls >= 3 to use MCX ladder. Otherwise, use CCX'):
        _linear_depth_ladder_ops(num_ladder_qubits)

# === Segment 20 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_kg24

def test_synth_mcx_1_kg24_negative_raises_s20_1():
    """Executes line 433: raise QiskitError for negative control qubits."""
    with pytest.raises(QiskitError) as exc_info:
        synth_mcx_1_kg24(-1)
    assert 'negative number of control qubits' in str(exc_info.value)

# === Segment 21 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_kg24

def _count_gate_s21(qc, name):
    return sum((1 for inst in qc.data if inst.operation.name == name))

@pytest.mark.parametrize('num_ctrl, expected_qubits, expected_gate', [(0, 1, 'x'), (1, 2, 'cx'), (2, 3, 'ccx')])
def test_synth_mcx_1_kg24_special_cases_s21_1(num_ctrl, expected_qubits, expected_gate):
    """Exercise line 438: return _synth_mcx_special_cases(num_ctrl_qubits).

    The condition `num_ctrl_qubits <= 2` must be True (and the earlier
    `num_ctrl_qubits < 0` guard must be False) for the special-cases
    branch to be taken.
    """
    qc = synth_mcx_1_kg24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == expected_qubits
    assert _count_gate_s21(qc, expected_gate) == 1
    for inst in qc.data:
        assert inst.operation.name not in ('measure', 'reset')

# === Segment 22 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_kg24

def test_synth_mcx_2_kg24_negative_raises_s22_1():
    """Line 615: synth_mcx_2_kg24 must raise QiskitError for negative control qubits."""
    with pytest.raises(QiskitError) as exc_info:
        synth_mcx_2_kg24(-1)
    assert 'negative number of control qubits' in str(exc_info.value)

# === Segment 23 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_kg24

def test_synth_mcx_2_kg24_special_cases_executes_line_620_s23_1():
    """
    Executes line 620 of synth_mcx_2_kg24:
        return _synth_mcx_special_cases(num_ctrl_qubits)

    This line is reached when 0 <= num_ctrl_qubits <= 2.
    """
    qc0 = synth_mcx_2_kg24(0)
    assert isinstance(qc0, QuantumCircuit)
    assert qc0.num_qubits == 1
    assert qc0.count_ops().get('x', 0) == 1
    qc1 = synth_mcx_2_kg24(1)
    assert isinstance(qc1, QuantumCircuit)
    assert qc1.num_qubits == 2
    assert qc1.count_ops().get('cx', 0) == 1
    qc2 = synth_mcx_2_kg24(2)
    assert isinstance(qc2, QuantumCircuit)
    assert qc2.num_qubits == 3
    assert qc2.count_ops().get('ccx', 0) == 1
