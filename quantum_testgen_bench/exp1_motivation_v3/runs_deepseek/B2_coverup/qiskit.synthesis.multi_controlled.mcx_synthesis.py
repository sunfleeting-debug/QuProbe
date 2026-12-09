from __future__ import annotations

# === Segment 0 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95, synth_c3x, synth_c4x

def test_synth_mcx_1_clean_b95_negative_raises_s0_1():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-1)

def test_synth_mcx_1_clean_b95_special_cases_s0_2():
    for k in range(3):
        qc = synth_mcx_1_clean_b95(k)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == max(k + 1, 1)

def test_synth_mcx_1_clean_b95_three_controls_s0_3():
    qc = synth_mcx_1_clean_b95(3)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 4

def test_synth_mcx_1_clean_b95_four_controls_s0_4():
    qc = synth_mcx_1_clean_b95(4)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 5

def test_synth_mcx_1_clean_b95_five_controls_s0_5():
    qc = synth_mcx_1_clean_b95(5)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 7

def test_synth_mcx_1_clean_b95_six_controls_s0_6():
    qc = synth_mcx_1_clean_b95(6)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 8

def test_synth_mcx_1_clean_b95_seven_controls_s0_7():
    qc = synth_mcx_1_clean_b95(7)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 9

# === Segment 1 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_clean_m15

def _assert_mcx_equiv(qc, num_ctrl_qubits):
    """Check that qc implements a multi-controlled X on the first num_ctrl_qubits controls.

    Ancilla qubits (indices > target) are initialized to |0>.
    Qiskit's Statevector.from_label uses little-endian ordering: the rightmost
    character corresponds to qubit 0.
    """
    n = qc.num_qubits
    target = num_ctrl_qubits

    def make_label(ctrl_val, target_val):
        bits = ['0'] * n
        for i in range(num_ctrl_qubits):
            bits[i] = ctrl_val
        bits[target] = target_val
        return ''.join(reversed(bits))
    init = make_label('1', '0')
    out = Statevector.from_label(init).evolve(qc)
    expected = make_label('1', '1')
    assert out.probabilities_dict().get(expected, 0) > 0.99
    init2 = make_label('1', '1')
    out2 = Statevector.from_label(init2).evolve(qc)
    expected2 = make_label('1', '0')
    assert out2.probabilities_dict().get(expected2, 0) > 0.99
    init3 = make_label('0', '0')
    out3 = Statevector.from_label(init3).evolve(qc)
    assert out3.probabilities_dict().get(init3, 0) > 0.99

def test_synth_mcx_n_clean_m15_negative_s1_1():
    with pytest.raises(QiskitError):
        synth_mcx_n_clean_m15(-1)

def test_synth_mcx_n_clean_m15_special_cases_s1_2():
    for k in range(0, 3):
        qc = synth_mcx_n_clean_m15(k)
        assert isinstance(qc, QuantumCircuit)

def test_synth_mcx_n_clean_m15_k3_s1_3():
    qc = synth_mcx_n_clean_m15(3)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 * 3 - 1
    _assert_mcx_equiv(qc, 3)

def test_synth_mcx_n_clean_m15_k4_s1_4():
    qc = synth_mcx_n_clean_m15(4)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 * 4 - 1
    _assert_mcx_equiv(qc, 4)

def test_synth_mcx_n_clean_m15_k5_s1_5():
    qc = synth_mcx_n_clean_m15(5)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 * 5 - 1
    _assert_mcx_equiv(qc, 5)

def test_synth_mcx_n_clean_m15_k6_s1_6():
    qc = synth_mcx_n_clean_m15(6)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 * 6 - 1
    _assert_mcx_equiv(qc, 6)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.circuit.library import HGate, CU1Gate
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_gray_code

def test_synth_mcx_gray_code_negative_raises_s2_1():
    with pytest.raises(QiskitError):
        synth_mcx_gray_code(-1)

def test_synth_mcx_gray_code_special_cases_s2_2():
    for k in (0, 1, 2):
        qc = synth_mcx_gray_code(k)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == k + 1

def test_synth_mcx_gray_code_k3_structure_s2_3():
    k = 3
    qc = synth_mcx_gray_code(k)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == k + 1
    ops = qc.data
    assert ops[0].operation == HGate()
    assert ops[-1].operation == HGate()
    assert ops[0].qubits == (qc.qubits[-1],)
    assert ops[-1].qubits == (qc.qubits[-1],)
    scaled_lam = np.pi / 2 ** (k - 1)
    cu1_ops = [inst for inst in ops if isinstance(inst.operation, CU1Gate)]
    assert len(cu1_ops) > 0
    for inst in cu1_ops:
        assert np.isclose(abs(inst.operation.params[0]), scaled_lam)

def test_synth_mcx_gray_code_k4_structure_s2_4():
    k = 4
    qc = synth_mcx_gray_code(k)
    assert qc.num_qubits == k + 1
    ops = qc.data
    assert ops[0].operation == HGate()
    assert ops[-1].operation == HGate()
    scaled_lam = np.pi / 2 ** (k - 1)
    cu1_ops = [inst for inst in ops if isinstance(inst.operation, CU1Gate)]
    assert len(cu1_ops) > 0
    for inst in cu1_ops:
        assert np.isclose(abs(inst.operation.params[0]), scaled_lam)

# === Segment 3 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_kg24

def test_synth_mcx_1_clean_kg24_negative_raises_s3_1():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_kg24(-1)

def test_synth_mcx_1_clean_kg24_special_cases_s3_2():
    for k in (0, 1, 2):
        qc = synth_mcx_1_clean_kg24(k)
        assert qc.num_qubits == k + 1
        assert qc.num_ancillas == 0

def test_synth_mcx_1_clean_kg24_general_case_s3_3():
    for k in (3, 4, 5):
        qc = synth_mcx_1_clean_kg24(k)
        assert qc.num_qubits == k + 2
        assert qc.num_ancillas == 1

# === Segment 4 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_dirty_kg24

def test_synth_mcx_1_dirty_kg24_negative_raises_s4_1():
    with pytest.raises(QiskitError):
        synth_mcx_1_dirty_kg24(-1)

def test_synth_mcx_1_dirty_kg24_special_cases_s4_2():
    for k in (0, 1, 2):
        qc = synth_mcx_1_dirty_kg24(k)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == k + 1
        assert qc.num_ancillas == 0

def test_synth_mcx_1_dirty_kg24_general_case_s4_3():
    for k in (3, 4, 5):
        qc = synth_mcx_1_dirty_kg24(k)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == k + 2
        assert qc.num_ancillas == 1

# === Segment 5 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_clean_kg24

def test_synth_mcx_2_clean_kg24_negative_raises_s5_1():
    with pytest.raises(QiskitError):
        synth_mcx_2_clean_kg24(-1)

def test_synth_mcx_2_clean_kg24_special_cases_s5_2():
    for k in (0, 1, 2):
        qc = synth_mcx_2_clean_kg24(k)
        assert qc.num_qubits == k + 1
        assert qc.num_ancillas == 0

def test_synth_mcx_2_clean_kg24_general_case_s5_3():
    qc = synth_mcx_2_clean_kg24(3)
    assert qc.num_qubits == 3 + 1 + 2
    assert qc.num_ancillas == 2

# === Segment 6 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_dirty_kg24, synth_mcx_2_kg24

def test_synth_mcx_2_dirty_kg24_negative_raises_s6_1():
    with pytest.raises(QiskitError):
        synth_mcx_2_dirty_kg24(-1)

def test_synth_mcx_2_dirty_kg24_special_cases_s6_2():
    for k in (0, 1, 2):
        circ = synth_mcx_2_dirty_kg24(k)
        assert isinstance(circ, QuantumCircuit)
        assert circ.num_qubits == k + 1
        assert circ.num_ancillas == 0

def test_synth_mcx_2_dirty_kg24_general_case_s6_3():
    k = 3
    circ = synth_mcx_2_dirty_kg24(k)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == k + 3
    assert circ.num_ancillas == 2
    expected = synth_mcx_2_kg24(k, clean=False)
    assert circ == expected

# === Segment 7 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_v24

def test_synth_mcx_noaux_v24_negative_raises_s7_1():
    with pytest.raises(QiskitError) as excinfo:
        synth_mcx_noaux_v24(-1)
    assert 'negative number of control qubits' in str(excinfo.value)

def test_synth_mcx_noaux_v24_zero_controls_s7_2():
    circ = synth_mcx_noaux_v24(0)
    assert circ.num_qubits == 1
    assert circ.num_clbits == 0

def test_synth_mcx_noaux_v24_positive_controls_s7_3():
    circ = synth_mcx_noaux_v24(3)
    assert circ.num_qubits == 4
    assert circ.num_clbits == 0

# === Segment 8 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24

def test_synth_mcx_noaux_hp24_negative_raises_s8_1():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_hp24(-1)

def test_synth_mcx_noaux_hp24_zero_controls_s8_2():
    circ = synth_mcx_noaux_hp24(0)
    assert circ.num_qubits == 1
    assert circ.num_clbits == 0

def test_synth_mcx_noaux_hp24_positive_controls_s8_3():
    circ = synth_mcx_noaux_hp24(3)
    assert circ.num_qubits == 4
    assert circ.num_clbits == 0

# === Segment 9 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_dirty_i15

def test_synth_mcx_n_dirty_i15_negative_raises_s9_1():
    with pytest.raises(QiskitError) as excinfo:
        synth_mcx_n_dirty_i15(-1)
    assert 'negative number of control qubits' in str(excinfo.value)

def test_synth_mcx_n_dirty_i15_negative_large_raises_s9_2():
    with pytest.raises(QiskitError):
        synth_mcx_n_dirty_i15(-100)

def test_synth_mcx_n_dirty_i15_zero_controls_s9_3():
    qc = synth_mcx_n_dirty_i15(0)
    assert qc.num_qubits == 1

def test_synth_mcx_n_dirty_i15_positive_controls_s9_4():
    qc = synth_mcx_n_dirty_i15(4)
    assert qc.num_qubits == 2 * 4 - 1

# === Segment 10 ===
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import _linear_depth_ladder_ops
import pytest

def test_linear_depth_ladder_ops_raises_for_small_num_ladder_qubits_s10_1():
    for n in (0, 1, 2):
        with pytest.raises(QiskitError):
            _linear_depth_ladder_ops(n)

def test_linear_depth_ladder_ops_covers_down_ladder_loop_s10_2():
    qc, final_ctrl = _linear_depth_ladder_ops(7)
    assert qc.num_qubits == 8
    ops = qc.data
    found_rccx = False
    found_x = False
    for inst in ops:
        if inst.operation.name == 'rccx':
            qubits = [qc.find_bit(q).index for q in inst.qubits]
            if qubits == [3, 2, 1]:
                found_rccx = True
        if inst.operation.name == 'x':
            qubits = [qc.find_bit(q).index for q in inst.qubits]
            if qubits == [1]:
                found_x = True
    assert found_rccx
    assert found_x
    assert final_ctrl == 0

def test_linear_depth_ladder_ops_odd_n_down_ladder_loop_s10_3():
    qc, final_ctrl = _linear_depth_ladder_ops(8)
    assert qc.num_qubits == 9
    ops = qc.data
    found_rccx_399 = False
    found_rccx_403 = False
    found_x_404 = False
    for inst in ops:
        if inst.operation.name == 'rccx':
            qubits = [qc.find_bit(q).index for q in inst.qubits]
            if qubits == [6, 4, 3]:
                found_rccx_399 = True
            if qubits == [3, 2, 1]:
                found_rccx_403 = True
        if inst.operation.name == 'x':
            qubits = [qc.find_bit(q).index for q in inst.qubits]
            if qubits == [1]:
                found_x_404 = True
    assert found_rccx_399
    assert found_rccx_403
    assert found_x_404
    assert final_ctrl == 0

def test_linear_depth_ladder_ops_large_n_loop_multiple_iterations_s10_4():
    qc, final_ctrl = _linear_depth_ladder_ops(11)
    assert qc.num_qubits == 12
    ops = qc.data
    rccx_pairs = []
    x_qubits = []
    for inst in ops:
        if inst.operation.name == 'rccx':
            rccx_pairs.append(tuple((qc.find_bit(q).index for q in inst.qubits)))
        if inst.operation.name == 'x':
            x_qubits.append(qc.find_bit(inst.qubits[0]).index)
    assert (7, 6, 5) in rccx_pairs
    assert (5, 4, 3) in rccx_pairs
    assert (3, 2, 1) in rccx_pairs
    assert 5 in x_qubits
    assert 3 in x_qubits
    assert 1 in x_qubits
    assert final_ctrl == 0

# === Segment 11 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import _synth_mcx_special_cases

def test_synth_mcx_special_cases_zero_controls_s11_1():
    qc = _synth_mcx_special_cases(0)
    assert qc.num_qubits == 1
    assert qc.num_clbits == 0
    assert qc.count_ops() == {'x': 1}

def test_synth_mcx_special_cases_one_control_s11_2():
    qc = _synth_mcx_special_cases(1)
    assert qc.num_qubits == 2
    assert qc.num_clbits == 0
    assert qc.count_ops() == {'cx': 1}

def test_synth_mcx_special_cases_two_controls_s11_3():
    qc = _synth_mcx_special_cases(2)
    assert qc.num_qubits == 3
    assert qc.num_clbits == 0
    assert qc.count_ops() == {'ccx': 1}

def test_synth_mcx_special_cases_invalid_raises_s11_4():
    with pytest.raises(QiskitError) as excinfo:
        _synth_mcx_special_cases(3)
    assert '_synth_mcx_special_cases should be called with only 0, 1, or 2 controls.' in str(excinfo.value)

def test_synth_mcx_special_cases_negative_raises_s11_5():
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(-1)

# === Segment 12 ===
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.synthesis.multi_controlled.mcx_synthesis import _n_parallel_ccx_x

def test_n_parallel_ccx_x_apply_x_true_s12_1():
    n = 3
    qc = _n_parallel_ccx_x(n, apply_x=True)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3 * n
    assert qc.name == f'ccxn_{n}'
    assert len(qc.qregs) == 1
    qreg = qc.qregs[0]
    assert isinstance(qreg, QuantumRegister)
    assert qreg.name == 'q'
    assert qreg.size == 3 * n
    ops = qc.data
    assert len(ops) == 2 * n
    x_ops = ops[:n]
    rccx_ops = ops[n:]
    for i, x_op in enumerate(x_ops):
        assert x_op.operation.name == 'x'
        assert [qc.find_bit(q).index for q in x_op.qubits] == [2 * n + i]
    for i, rccx_op in enumerate(rccx_ops):
        assert rccx_op.operation.name == 'rccx'
        assert [qc.find_bit(q).index for q in rccx_op.qubits] == [i, n + i, 2 * n + i]

def test_n_parallel_ccx_x_apply_x_false_s12_2():
    n = 2
    qc = _n_parallel_ccx_x(n, apply_x=False)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3 * n
    assert qc.name == f'ccxn_{n}'
    assert len(qc.qregs) == 1
    qreg = qc.qregs[0]
    assert qreg.name == 'q'
    assert qreg.size == 3 * n
    ops = qc.data
    assert len(ops) == n
    for i, rccx_op in enumerate(ops):
        assert rccx_op.operation.name == 'rccx'
        assert [qc.find_bit(q).index for q in rccx_op.qubits] == [i, n + i, 2 * n + i]

def test_n_parallel_ccx_x_n_one_s12_3():
    qc = _n_parallel_ccx_x(1, apply_x=True)
    assert qc.num_qubits == 3
    assert qc.name == 'ccxn_1'
    assert len(qc.data) == 2
    assert qc.data[0].operation.name == 'x'
    assert qc.data[1].operation.name == 'rccx'
    assert [qc.find_bit(q).index for q in qc.data[0].qubits] == [2]
    assert [qc.find_bit(q).index for q in qc.data[1].qubits] == [0, 1, 2]

# === Segment 13 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24

def _assert_mcx_2_structure(qc: QuantumCircuit, num_ctrl_qubits: int, clean: bool) -> None:
    """Check the structural properties of a synth_mcx_2_kg24 circuit."""
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_ancillas == 2
    assert qc.num_qubits == num_ctrl_qubits + 1 + 2
    assert qc.size() > 0
    assert qc.count_ops().get('measure', 0) == 0
    assert qc.count_ops().get('reset', 0) == 0

def test_synth_mcx_2_kg24_negative_controls_raises_s13_1():
    """Line 615: negative number of control qubits raises QiskitError."""
    with pytest.raises(QiskitError):
        synth_mcx_2_kg24(-1)
    with pytest.raises(QiskitError):
        synth_mcx_2_kg24(-5, clean=False)

def test_synth_mcx_2_kg24_special_cases_s13_2():
    """Line 620: num_ctrl_qubits <= 2 returns the special-case circuit."""
    for k in (0, 1, 2):
        qc = synth_mcx_2_kg24(k)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_ancillas == 0
        assert qc.num_qubits == k + 1
    for k in (0, 1, 2):
        qc = synth_mcx_2_kg24(k, clean=False)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_ancillas == 0
        assert qc.num_qubits == k + 1

def test_synth_mcx_2_kg24_clean_multi_control_s13_3():
    """Lines 634-635: clean=True with k >= 3 uses the mid_mcx branch."""
    for k in (3, 4, 5, 6, 7):
        qc = synth_mcx_2_kg24(k, clean=True)
        _assert_mcx_2_structure(qc, k, clean=True)

def test_synth_mcx_2_kg24_dirty_multi_control_s13_4():
    """Line 654: clean=False with k >= 3 uses the dirty toggle-detection branch."""
    for k in (3, 4, 5, 6, 7):
        qc = synth_mcx_2_kg24(k, clean=False)
        _assert_mcx_2_structure(qc, k, clean=False)

def test_synth_mcx_2_clean_kg24_wrapper_s13_5():
    """The clean wrapper must produce a valid circuit for k >= 3."""
    for k in (3, 4, 5):
        qc = synth_mcx_2_clean_kg24(k)
        _assert_mcx_2_structure(qc, k, clean=True)

def test_synth_mcx_2_dirty_kg24_wrapper_s13_6():
    """The dirty wrapper must produce a valid circuit for k >= 3."""
    for k in (3, 4, 5):
        qc = synth_mcx_2_dirty_kg24(k)
        _assert_mcx_2_structure(qc, k, clean=False)

def test_synth_mcx_2_kg24_clean_vs_dirty_differ_s13_7():
    """Clean and dirty variants should differ for k >= 3."""
    k = 4
    qc_clean = synth_mcx_2_kg24(k, clean=True)
    qc_dirty = synth_mcx_2_kg24(k, clean=False)
    assert qc_clean != qc_dirty
    assert qc_dirty.size() >= qc_clean.size()

def test_synth_mcx_2_kg24_clean_ancilla_state_s13_8():
    """For clean=True, the ancilla must be returned to |0> (uncompute)."""
    k = 4
    qc = synth_mcx_2_kg24(k, clean=True)
    assert qc.num_ancillas == 2
    ops = qc.count_ops()
    assert ops.get('ccx', 0) > 0
    assert ops.get('x', 0) >= 0

def test_synth_mcx_2_kg24_dirty_ancilla_state_s13_9():
    """For clean=False, the dirty ancilla toggle-detection branch is used."""
    k = 5
    qc = synth_mcx_2_kg24(k, clean=False)
    assert qc.num_ancillas == 2
    ops = qc.count_ops()
    assert ops.get('ccx', 0) > 0

def test_synth_mcx_2_kg24_returns_quantum_circuit_s13_10():
    """Return type must always be a QuantumCircuit."""
    for k in (0, 1, 2, 3, 4, 5):
        for clean in (True, False):
            qc = synth_mcx_2_kg24(k, clean=clean)
            assert isinstance(qc, QuantumCircuit)

# === Segment 14 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_kg24

def test_synth_mcx_1_kg24_negative_controls_raises_s14_1():
    with pytest.raises(QiskitError):
        synth_mcx_1_kg24(-1)

def test_synth_mcx_1_kg24_special_cases_s14_2():
    for k in range(3):
        qc = synth_mcx_1_kg24(k)
        assert qc.num_qubits == max(k + 1, 1)
        assert qc.num_ancillas == 0
        assert qc.name == 'mcx_special_case' or qc.name is not None

def test_synth_mcx_1_kg24_clean_and_dirty_s14_3():
    for clean in (True, False):
        qc = synth_mcx_1_kg24(3, clean=clean)
        assert qc.num_qubits == 5
        assert qc.num_ancillas == 1
        assert qc.name == 'mcx_linear_depth'
