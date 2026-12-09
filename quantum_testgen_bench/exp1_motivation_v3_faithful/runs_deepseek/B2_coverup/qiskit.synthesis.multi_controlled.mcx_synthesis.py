# === Segment 0 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95

def _check_mcx(qc, num_ctrl_qubits, has_ancilla):
    """Verify qc acts as an MCX on the first k+1 qubits.

    If has_ancilla is True, the circuit has k+2 qubits and the last qubit
    (ancilla) must be left unchanged. Otherwise the circuit has k+1 qubits.
    """
    n = num_ctrl_qubits + 2 if has_ancilla else num_ctrl_qubits + 1
    assert qc.num_qubits == n
    test_states = [0, 1, 2 ** num_ctrl_qubits, 2 ** n - 1]
    for state in test_states:
        sv = Statevector.from_int(state, 2 ** n).evolve(qc)
        controls_all_one = all((state >> i & 1 for i in range(num_ctrl_qubits)))
        target_bit = state >> num_ctrl_qubits & 1
        expected_target = target_bit ^ (1 if controls_all_one else 0)
        expected = state
        if expected_target != target_bit:
            expected ^= 1 << num_ctrl_qubits
        if has_ancilla:
            assert expected >> n - 1 & 1 == state >> n - 1 & 1
        expected_sv = Statevector.from_int(expected, 2 ** n)
        assert sv.equiv(expected_sv)

def test_synth_mcx_1_clean_b95_negative_raises_s0_1():
    """Lines 175-178: negative number of control qubits raises QiskitError."""
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-1)
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-5)

def test_synth_mcx_1_clean_b95_special_cases_s0_2():
    """Line 180-181: num_ctrl_qubits <= 2 delegates to special cases."""
    qc0 = synth_mcx_1_clean_b95(0)
    assert qc0.num_qubits == 1
    _check_mcx(qc0, 0, has_ancilla=False)
    qc1 = synth_mcx_1_clean_b95(1)
    assert qc1.num_qubits == 2
    _check_mcx(qc1, 1, has_ancilla=False)
    qc2 = synth_mcx_1_clean_b95(2)
    assert qc2.num_qubits == 3
    _check_mcx(qc2, 2, has_ancilla=False)

def test_synth_mcx_1_clean_b95_c3x_s0_3():
    """Line 183-184: num_ctrl_qubits == 3 returns synth_c3x()."""
    qc = synth_mcx_1_clean_b95(3)
    assert qc.num_qubits == 4
    _check_mcx(qc, 3, has_ancilla=False)

def test_synth_mcx_1_clean_b95_c4x_s0_4():
    """Line 186-187: num_ctrl_qubits == 4 returns synth_c4x()."""
    qc = synth_mcx_1_clean_b95(4)
    assert qc.num_qubits == 5
    _check_mcx(qc, 4, has_ancilla=False)

@pytest.mark.parametrize('num_ctrl_qubits', [5, 6])
def test_synth_mcx_1_clean_b95_general_s0_5(num_ctrl_qubits):
    """Lines 189-219: general construction with a single clean ancillary qubit."""
    qc = synth_mcx_1_clean_b95(num_ctrl_qubits)
    _check_mcx(qc, num_ctrl_qubits, has_ancilla=True)

def test_synth_mcx_1_clean_b95_general_odd_even_s0_6():
    """Exercise both odd and even control counts to cover the middle split."""
    for num_ctrl_qubits in (5, 6):
        qc = synth_mcx_1_clean_b95(num_ctrl_qubits)
        _check_mcx(qc, num_ctrl_qubits, has_ancilla=True)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import QuantumRegister, AncillaRegister
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_kg24, _build_logn_depth_ccx_ladder

def _mcx_reference(num_ctrl_qubits):
    """Reference MCX circuit with num_ctrl_qubits controls and 1 target."""
    qc = QuantumCircuit(num_ctrl_qubits + 1)
    qc.mcx(list(range(num_ctrl_qubits)), num_ctrl_qubits)
    return qc

def _assert_mcx_equivalent(circuit, num_ctrl_qubits, clean):
    """
    Verify that `circuit` (with num_ctrl_qubits controls, 1 target, 2 ancillas)
    implements an MCX on the controls/target, and that the ancillas are returned
    to their initial state when clean=True.
    """
    n = num_ctrl_qubits + 1
    total = n + 2
    for i in range(2 ** n):
        bits = [i >> b & 1 for b in range(n)]
        init = bits + [0, 0]
        sv_in = Statevector.from_int(sum((v << idx for idx, v in enumerate(init))), dims=2 ** total)
        sv_out = sv_in.evolve(circuit)
        all_ctrl = all(bits[:num_ctrl_qubits])
        expected = list(bits)
        if all_ctrl:
            expected[num_ctrl_qubits] ^= 1
        expected_anc = [0, 0]
        probs = sv_out.probabilities_dict()
        nonzero = [(k, v) for k, v in probs.items() if v > 1e-09]
        assert len(nonzero) == 1
        out_str, prob = nonzero[0]
        assert prob == pytest.approx(1.0, abs=1e-09)
        out_bits = [int(c) for c in out_str[::-1]]
        assert out_bits[:n] == expected, f'MCX mismatch for input {bits}: got {out_bits[:n]}, expected {expected}'
        if clean:
            assert out_bits[n:] == expected_anc, f'Ancilla not restored for input {bits}: got {out_bits[n:]}'

def test_synth_mcx_2_kg24_negative_controls_raises_s1_1():
    """Line 614-616: negative num_ctrl_qubits raises QiskitError."""
    with pytest.raises(QiskitError):
        synth_mcx_2_kg24(-1)
    with pytest.raises(QiskitError):
        synth_mcx_2_kg24(-5, clean=False)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_2_kg24_special_cases_s1_2(num_ctrl):
    """Lines 619-620: num_ctrl_qubits <= 2 returns special-case circuits."""
    qc = synth_mcx_2_kg24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1
    ref = _mcx_reference(num_ctrl)
    from qiskit.quantum_info import Operator
    assert Operator(qc).equiv(Operator(ref))

@pytest.mark.parametrize('num_ctrl', [3, 4, 5, 6, 7, 8])
def test_synth_mcx_2_kg24_clean_s1_3(num_ctrl):
    """Lines 622-643, 661: clean=True path (both ccx and mid_mcx branches)."""
    qc = synth_mcx_2_kg24(num_ctrl, clean=True)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1 + 2
    _assert_mcx_equivalent(qc, num_ctrl, clean=True)

@pytest.mark.parametrize('num_ctrl', [3, 4, 5, 6, 7, 8])
def test_synth_mcx_2_kg24_dirty_s1_4(num_ctrl):
    """Lines 645-659: clean=False path (both ccx and mid_mcx branches)."""
    qc = synth_mcx_2_kg24(num_ctrl, clean=False)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1 + 2
    _assert_mcx_equivalent(qc, num_ctrl, clean=False)

def test_synth_mcx_2_kg24_both_final_ctrls_branches_s1_5():
    """
    Ensure both the `len(final_ctrls) == 1` branch (line 631-632) and the
    `else` branch (line 633-642) are exercised for clean=True, and similarly
    for the dirty path (lines 651-652 and 653-658).
    """
    seen_single = False
    seen_multi = False
    for num_ctrl in range(3, 20):
        _, final_ctrls = _build_logn_depth_ccx_ladder(num_ctrl, list(range(num_ctrl)))
        if len(final_ctrls) == 1:
            seen_single = True
        else:
            seen_multi = True
        if seen_single and seen_multi:
            break
    assert seen_single, 'No num_ctrl_qubits produced a single final control'
    assert seen_multi, 'No num_ctrl_qubits produced multiple final controls'
    for num_ctrl in range(3, 20):
        _, final_ctrls = _build_logn_depth_ccx_ladder(num_ctrl, list(range(num_ctrl)))
        if len(final_ctrls) == 1:
            qc_clean = synth_mcx_2_kg24(num_ctrl, clean=True)
            qc_dirty = synth_mcx_2_kg24(num_ctrl, clean=False)
            _assert_mcx_equivalent(qc_clean, num_ctrl, clean=True)
            _assert_mcx_equivalent(qc_dirty, num_ctrl, clean=False)
            break
    for num_ctrl in range(3, 20):
        _, final_ctrls = _build_logn_depth_ccx_ladder(num_ctrl, list(range(num_ctrl)))
        if len(final_ctrls) > 1:
            qc_clean = synth_mcx_2_kg24(num_ctrl, clean=True)
            qc_dirty = synth_mcx_2_kg24(num_ctrl, clean=False)
            _assert_mcx_equivalent(qc_clean, num_ctrl, clean=True)
            _assert_mcx_equivalent(qc_dirty, num_ctrl, clean=False)
            break

def test_synth_mcx_2_kg24_register_names_and_ancilla_type_s1_6():
    """Verify the circuit structure: register names and ancilla register type."""
    num_ctrl = 4
    qc = synth_mcx_2_kg24(num_ctrl, clean=True)
    reg_names = {reg.name for reg in qc.qregs}
    assert 'ctrl' in reg_names
    assert 'targ' in reg_names
    assert 'anc' in reg_names
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1
    assert isinstance(anc_regs[0], AncillaRegister)
    assert len(anc_regs[0]) == 2
    ctrl_regs = [reg for reg in qc.qregs if reg.name == 'ctrl']
    assert len(ctrl_regs) == 1
    assert isinstance(ctrl_regs[0], QuantumRegister)
    assert len(ctrl_regs[0]) == num_ctrl

# === Segment 2 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_clean_m15

def test_synth_mcx_n_clean_m15_negative_raises_s2_1():
    with pytest.raises(QiskitError):
        synth_mcx_n_clean_m15(-1)

def test_synth_mcx_n_clean_m15_special_cases_s2_2():
    for k in range(3):
        qc = synth_mcx_n_clean_m15(k)
        assert isinstance(qc, QuantumCircuit)

def test_synth_mcx_n_clean_m15_k3_s2_3():
    qc = synth_mcx_n_clean_m15(3)
    assert qc.num_qubits == 2 * 3 - 1
    assert qc.num_ancillas == 0

def test_synth_mcx_n_clean_m15_k4_s2_4():
    qc = synth_mcx_n_clean_m15(4)
    assert qc.num_qubits == 2 * 4 - 1
    assert qc.num_ancillas == 0

def test_synth_mcx_n_clean_m15_k5_s2_5():
    qc = synth_mcx_n_clean_m15(5)
    assert qc.num_qubits == 2 * 5 - 1
    assert qc.num_ancillas == 0

# === Segment 3 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_kg24

def test_synth_mcx_1_kg24_negative_controls_raises_s3_1():
    """Line 433: negative number of control qubits must raise QiskitError."""
    with pytest.raises(QiskitError):
        synth_mcx_1_kg24(-1)
    with pytest.raises(QiskitError):
        synth_mcx_1_kg24(-5, clean=False)

def test_synth_mcx_1_kg24_special_cases_s3_2():
    """Line 438: num_ctrl_qubits <= 2 returns the special-case circuits."""
    qc0 = synth_mcx_1_kg24(0)
    assert isinstance(qc0, QuantumCircuit)
    assert qc0.num_qubits == 1
    assert qc0.count_ops().get('x') == 1
    qc1 = synth_mcx_1_kg24(1)
    assert qc1.num_qubits == 2
    assert qc1.count_ops().get('cx') == 1
    qc2 = synth_mcx_1_kg24(2)
    assert qc2.num_qubits == 3
    assert qc2.count_ops().get('ccx') == 1
    qc2_dirty = synth_mcx_1_kg24(2, clean=False)
    assert qc2_dirty.num_qubits == 3
    assert qc2_dirty.count_ops().get('ccx') == 1

def test_synth_mcx_1_kg24_dirty_ancilla_s3_3():
    """Lines 459-461: clean=False triggers the toggle-detection branch."""
    num_ctrl = 4
    qc_clean = synth_mcx_1_kg24(num_ctrl, clean=True)
    qc_dirty = synth_mcx_1_kg24(num_ctrl, clean=False)
    assert isinstance(qc_dirty, QuantumCircuit)
    assert qc_dirty.size() > qc_clean.size()
    assert qc_dirty.num_qubits == num_ctrl + 2
    from qiskit.quantum_info import Statevector
    n = qc_dirty.num_qubits
    init = QuantumCircuit(n)
    for i in range(num_ctrl):
        init.x(i)
    init.compose(qc_dirty, inplace=True)
    sv = Statevector.from_instruction(init)
    idx = max(range(len(sv)), key=lambda k: abs(sv[k]))
    bits = format(idx, f'0{n}b')
    target_bit = bits[n - 1 - num_ctrl]
    assert target_bit == '1'

def test_synth_mcx_1_kg24_dirty_ancilla_controls_not_all_one_s3_4():
    """Dirty branch must not flip target when controls are not all one."""
    from qiskit.quantum_info import Statevector
    num_ctrl = 3
    qc_dirty = synth_mcx_1_kg24(num_ctrl, clean=False)
    n = qc_dirty.num_qubits
    init = QuantumCircuit(n)
    init.compose(qc_dirty, inplace=True)
    sv = Statevector.from_instruction(init)
    idx = max(range(len(sv)), key=lambda k: abs(sv[k]))
    bits = format(idx, f'0{n}b')
    target_bit = bits[n - 1 - num_ctrl]
    assert target_bit == '0'

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import HGate, CU1Gate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_gray_code

def test_synth_mcx_gray_code_negative_raises_s4_1():
    with pytest.raises(QiskitError):
        synth_mcx_gray_code(-1)

def test_synth_mcx_gray_code_special_cases_s4_2():
    for num_ctrl in range(3):
        qc = synth_mcx_gray_code(num_ctrl)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == num_ctrl + 1

def test_synth_mcx_gray_code_general_s4_3():
    num_ctrl = 3
    qc = synth_mcx_gray_code(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1
    ops = qc.data
    assert ops[0].operation.name == 'h'
    assert ops[0].qubits == (qc.qubits[-1],)
    assert ops[-1].operation.name == 'h'
    assert ops[-1].qubits == (qc.qubits[-1],)
    scaled_lam = np.pi / 2 ** (num_ctrl - 1)
    bottom_gate = CU1Gate(scaled_lam)
    q = QuantumRegister(num_ctrl + 1, name='q')
    from qiskit.synthesis.multi_controlled.gray_code import gray_code_chain
    definition = gray_code_chain(q, num_ctrl, bottom_gate)
    assert len(ops) == len(definition) + 2
    expected = QuantumCircuit(q)
    expected._append(HGate(), [q[-1]], [])
    for instr, qargs, cargs in definition:
        expected._append(instr, qargs, cargs)
    expected._append(HGate(), [q[-1]], [])
    from qiskit.quantum_info import Operator
    assert Operator(qc) == Operator(expected)

# === Segment 5 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_kg24

def test_synth_mcx_1_clean_kg24_negative_raises_s5_1():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_kg24(-1)

def test_synth_mcx_1_clean_kg24_special_cases_s5_2():
    for num_ctrl_qubits, expected in [(0, 'x'), (1, 'cx'), (2, 'ccx')]:
        circuit = synth_mcx_1_clean_kg24(num_ctrl_qubits)
        assert isinstance(circuit, QuantumCircuit)
        assert circuit.count_ops().get(expected, 0) == 1
        assert circuit.num_qubits == num_ctrl_qubits + 1

# === Segment 6 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_dirty_kg24

def test_synth_mcx_1_dirty_kg24_negative_raises_s6_1():
    with pytest.raises(QiskitError):
        synth_mcx_1_dirty_kg24(-1)

def test_synth_mcx_1_dirty_kg24_special_cases_s6_2():
    for num_ctrl_qubits in range(3):
        circuit = synth_mcx_1_dirty_kg24(num_ctrl_qubits)
        assert isinstance(circuit, QuantumCircuit)
        assert circuit.num_qubits == num_ctrl_qubits + 1
        assert circuit.num_ancillas == 0

def test_synth_mcx_1_dirty_kg24_general_case_s6_3():
    num_ctrl_qubits = 3
    circuit = synth_mcx_1_dirty_kg24(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == num_ctrl_qubits + 2
    assert circuit.num_ancillas == 1

# === Segment 7 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_clean_kg24

def test_synth_mcx_2_clean_kg24_negative_raises_s7_1():
    with pytest.raises(QiskitError):
        synth_mcx_2_clean_kg24(-1)

def test_synth_mcx_2_clean_kg24_special_cases_s7_2():
    for num_ctrl_qubits in range(3):
        circuit = synth_mcx_2_clean_kg24(num_ctrl_qubits)
        assert isinstance(circuit, QuantumCircuit)
        assert circuit.num_qubits == num_ctrl_qubits + 1
        assert circuit.num_ancillas == 0

def test_synth_mcx_2_clean_kg24_general_case_s7_3():
    num_ctrl_qubits = 3
    circuit = synth_mcx_2_clean_kg24(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == num_ctrl_qubits + 1 + 2
    assert circuit.num_ancillas == 2

# === Segment 8 ===
from qiskit.exceptions import QiskitError
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_dirty_kg24
import pytest

def test_synth_mcx_2_dirty_kg24_negative_raises_s8_1():
    with pytest.raises(QiskitError):
        synth_mcx_2_dirty_kg24(-1)

def test_synth_mcx_2_dirty_kg24_special_cases_s8_2():
    for k in range(3):
        qc = synth_mcx_2_dirty_kg24(k)
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == k + 1
        assert qc.num_ancillas == 0

def test_synth_mcx_2_dirty_kg24_general_case_s8_3():
    k = 3
    qc = synth_mcx_2_dirty_kg24(k)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == k + 1 + 2
    assert qc.num_ancillas == 2

# === Segment 9 ===
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_v24
import pytest

def test_synth_mcx_noaux_v24_negative_raises_s9_1():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_v24(-1)

def test_synth_mcx_noaux_v24_zero_controls_s9_2():
    circ = synth_mcx_noaux_v24(0)
    assert circ.num_qubits == 1

def test_synth_mcx_noaux_v24_positive_controls_s9_3():
    circ = synth_mcx_noaux_v24(3)
    assert circ.num_qubits == 4

# === Segment 10 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24

def test_synth_mcx_noaux_hp24_negative_raises_s10_1():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_hp24(-1)

def test_synth_mcx_noaux_hp24_zero_controls_s10_2():
    circ = synth_mcx_noaux_hp24(0)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 1

def test_synth_mcx_noaux_hp24_positive_controls_s10_3():
    circ = synth_mcx_noaux_hp24(3)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 4

# === Segment 11 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_dirty_i15

def test_synth_mcx_n_dirty_i15_negative_raises_s11_1():
    with pytest.raises(QiskitError):
        synth_mcx_n_dirty_i15(-1)

def test_synth_mcx_n_dirty_i15_negative_raises_with_flags_s11_2():
    with pytest.raises(QiskitError):
        synth_mcx_n_dirty_i15(-5, relative_phase=True, action_only=True)

# === Segment 12 ===
import pytest
from qiskit.synthesis.multi_controlled.mcx_synthesis import _build_logn_depth_ccx_ladder

class _TruncatingList(list):
    """A list subclass that preserves its type on slicing and truncates
    start-only slices (used for ccx_y) by one element.

    This breaks the internal invariant that len(ccx_x) == len(ccx_y) == ccx_n,
    which is otherwise impossible to violate with a plain list.
    """

    def __getitem__(self, item):
        result = super().__getitem__(item)
        if isinstance(item, slice):
            result = _TruncatingList(result)
            if item.stop is None and item.start is not None and (item.start >= 1):
                if len(result) > 0:
                    return _TruncatingList(result[:-1])
        return result

def test_build_logn_depth_ccx_ladder_raises_on_invalid_ccx_params_s12_1():
    ctrls = _TruncatingList([1, 2])
    with pytest.raises(TypeError):
        _build_logn_depth_ccx_ladder(0, ctrls)

# === Segment 13 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.circuit import QuantumCircuit
from qiskit.synthesis.multi_controlled.mcx_synthesis import _linear_depth_ladder_ops

def test_linear_depth_ladder_ops_raises_for_small_num_qubits_s13_1():
    """Line 381: num_ladder_qubits <= 2 must raise QiskitError."""
    for num in (0, 1, 2):
        with pytest.raises(QiskitError):
            _linear_depth_ladder_ops(num)

def test_linear_depth_ladder_ops_even_n_target_positive_and_down_ladder_s13_2():
    """Lines 399-400 and 403-404: even n with target > 0 and non-empty down-ladder."""
    num_ladder_qubits = 9
    n = num_ladder_qubits + 1
    qc, final_ctrl = _linear_depth_ladder_ops(num_ladder_qubits)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == n
    a, b, target = (n - 1, n - 4, n - 5)
    assert target == 5
    assert target > 0
    up_iters = len(range(2, n - 2, 2))
    down_iters = len(range(target, 2, -2))
    assert down_iters == 2
    expected_rccx = up_iters + 1 + down_iters
    expected_x = up_iters + 1 + down_iters
    rccx_count = sum((1 for inst in qc.data if inst.operation.name == 'rccx'))
    x_count = sum((1 for inst in qc.data if inst.operation.name == 'x'))
    assert rccx_count == expected_rccx
    assert x_count == expected_x
    mid_second_ctrl = 1 + max(0, 6 - n)
    assert final_ctrl == mid_second_ctrl - 1
    assert final_ctrl == 0

def test_linear_depth_ladder_ops_odd_n_target_positive_and_down_ladder_s13_3():
    """Lines 399-400 and 403-404: odd n with target > 0 and non-empty down-ladder."""
    num_ladder_qubits = 10
    n = num_ladder_qubits + 1
    qc, final_ctrl = _linear_depth_ladder_ops(num_ladder_qubits)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == n
    a, b, target = (n - 3, n - 5, n - 6)
    assert target == 5
    assert target > 0
    up_iters = len(range(2, n - 2, 2))
    down_iters = len(range(target, 2, -2))
    assert down_iters == 2
    expected_rccx = up_iters + 1 + down_iters
    expected_x = up_iters + 1 + down_iters
    rccx_count = sum((1 for inst in qc.data if inst.operation.name == 'rccx'))
    x_count = sum((1 for inst in qc.data if inst.operation.name == 'x'))
    assert rccx_count == expected_rccx
    assert x_count == expected_x
    mid_second_ctrl = 1 + max(0, 6 - n)
    assert final_ctrl == mid_second_ctrl - 1
    assert final_ctrl == 0

# === Segment 14 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled.mcx_synthesis import _synth_mcx_special_cases

def test_synth_mcx_special_cases_invalid_raises_s14_1():
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(3)

def test_synth_mcx_special_cases_zero_s14_2():
    qc = _synth_mcx_special_cases(0)
    assert qc.num_qubits == 1
    assert qc.count_ops().get('x') == 1

def test_synth_mcx_special_cases_one_s14_3():
    qc = _synth_mcx_special_cases(1)
    assert qc.num_qubits == 2
    assert qc.count_ops().get('cx') == 1

def test_synth_mcx_special_cases_two_s14_4():
    qc = _synth_mcx_special_cases(2)
    assert qc.num_qubits == 3
    assert qc.count_ops().get('ccx') == 1

# === Segment 15 ===
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.synthesis.multi_controlled.mcx_synthesis import _n_parallel_ccx_x

def test_n_parallel_ccx_x_apply_x_false_s15_1():
    """Test _n_parallel_ccx_x with apply_x=False (branch 351->354)."""
    n = 2
    qc = _n_parallel_ccx_x(n, apply_x=False)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3 * n
    assert qc.name == f'ccxn_{n}'
    x_gates = [inst for inst in qc.data if inst.operation.name == 'x']
    assert len(x_gates) == 0
    rccx_gates = [inst for inst in qc.data if inst.operation.name == 'rccx']
    assert len(rccx_gates) == n
    q = qc.qregs[0]
    qr_a, qr_b, qr_target = (q[:n], q[n:2 * n], q[2 * n:])
    for i, rccx_inst in enumerate(rccx_gates):
        assert list(rccx_inst.qubits) == [qr_a[i], qr_b[i], qr_target[i]]

def test_n_parallel_ccx_x_apply_x_true_s15_2():
    """Test _n_parallel_ccx_x with apply_x=True for comparison."""
    n = 3
    qc = _n_parallel_ccx_x(n, apply_x=True)
    assert qc.num_qubits == 3 * n
    assert qc.name == f'ccxn_{n}'
    x_gates = [inst for inst in qc.data if inst.operation.name == 'x']
    assert len(x_gates) == n
    q = qc.qregs[0]
    qr_target = q[2 * n:]
    for i, x_inst in enumerate(x_gates):
        assert list(x_inst.qubits) == [qr_target[i]]
    rccx_gates = [inst for inst in qc.data if inst.operation.name == 'rccx']
    assert len(rccx_gates) == n
