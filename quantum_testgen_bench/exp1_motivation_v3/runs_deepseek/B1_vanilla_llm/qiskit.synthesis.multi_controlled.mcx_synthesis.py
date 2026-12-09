import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector
from qiskit.synthesis.multi_controlled.mcx_synthesis import (
    synth_mcx_n_dirty_i15,
    synth_mcx_n_clean_m15,
    synth_mcx_1_clean_b95,
    synth_mcx_gray_code,
    synth_mcx_noaux_v24,
    synth_mcx_noaux_hp24,
    synth_mcx_1_kg24,
    synth_mcx_1_clean_kg24,
    synth_mcx_1_dirty_kg24,
    synth_mcx_2_kg24,
    synth_mcx_2_clean_kg24,
    synth_mcx_2_dirty_kg24,
    synth_c3x,
    synth_c4x,
    _synth_mcx_special_cases,
    _n_parallel_ccx_x,
    _linear_depth_ladder_ops,
    _build_logn_depth_ccx_ladder,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mcx_reference(num_ctrl_qubits):
    """Reference MCX circuit with num_ctrl_qubits controls and 1 target."""
    qc = QuantumCircuit(num_ctrl_qubits + 1)
    qc.mcx(list(range(num_ctrl_qubits)), num_ctrl_qubits)
    return qc


def _assert_mcx_equivalent(circuit, num_ctrl_qubits, num_ancillas=0):
    """Check that the circuit implements an MCX on the first num_ctrl_qubits+1 qubits,
    with ancillas (if any) starting in |0>.

    Since ancillas may not be returned to |0> (dirty/clean ancilla schemes), we
    verify the action on all computational basis states of the controls+target
    with ancillas initialized to |0>, and check that the controls and target
    match the expected MCX behavior.
    """
    n = num_ctrl_qubits + 1
    total = n + num_ancillas

    for basis in range(1 << num_ctrl_qubits):
        # Build initial state: controls set per basis, target=0, ancillas=0
        init = QuantumCircuit(total)
        for i in range(num_ctrl_qubits):
            if (basis >> i) & 1:
                init.x(i)
        init.compose(circuit, inplace=True)
        sv = Statevector(init)

        # Expected: target flips iff all controls are 1
        all_ones = basis == (1 << num_ctrl_qubits) - 1
        expected_target = 1 if all_ones else 0

        # Find the state with highest probability and check controls+target
        probs = np.abs(sv.data) ** 2
        idx = int(np.argmax(probs))
        # Extract control bits and target bit from idx (little-endian)
        ctrl_bits = [(idx >> i) & 1 for i in range(num_ctrl_qubits)]
        target_bit = (idx >> num_ctrl_qubits) & 1

        assert ctrl_bits == [(basis >> i) & 1 for i in range(num_ctrl_qubits)], (
            f"Controls changed for basis {basis}"
        )
        assert target_bit == expected_target, (
            f"Target wrong for basis {basis}: got {target_bit}, expected {expected_target}"
        )


def _assert_ccx_action(circuit, n):
    """Check that a circuit on 3n qubits acts as n parallel CCX gates
    (up to relative phase), i.e. for each triple (a_i, b_i, t_i),
    t_i flips iff a_i and b_i are both 1.
    """
    total = 3 * n
    for basis in range(1 << total):
        init = QuantumCircuit(total)
        for i in range(total):
            if (basis >> i) & 1:
                init.x(i)
        init.compose(circuit, inplace=True)
        sv = Statevector(init)

        # Expected output: for each triple, t_i = a_i AND b_i
        expected = basis
        for i in range(n):
            a = (basis >> i) & 1
            b = (basis >> (n + i)) & 1
            t = a & b
            # clear target bit
            expected &= ~(1 << (2 * n + i))
            expected |= t << (2 * n + i)

        probs = np.abs(sv.data) ** 2
        idx = int(np.argmax(probs))
        assert idx == expected, (
            f"CCX action mismatch for basis {basis}: got {idx}, expected {expected}"
        )


# ---------------------------------------------------------------------------
# Special cases
# ---------------------------------------------------------------------------

def test_special_cases_zero():
    qc = _synth_mcx_special_cases(0)
    assert qc.num_qubits == 1
    ref = QuantumCircuit(1)
    ref.x(0)
    assert Operator(qc) == Operator(ref)


def test_special_cases_one():
    qc = _synth_mcx_special_cases(1)
    assert qc.num_qubits == 2
    ref = QuantumCircuit(2)
    ref.cx(0, 1)
    assert Operator(qc) == Operator(ref)


def test_special_cases_two():
    qc = _synth_mcx_special_cases(2)
    assert qc.num_qubits == 3
    ref = QuantumCircuit(3)
    ref.ccx(0, 1, 2)
    assert Operator(qc) == Operator(ref)


def test_special_cases_invalid():
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(3)


# ---------------------------------------------------------------------------
# synth_mcx_n_dirty_i15
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctrl", [0, 1, 2, 3, 4, 5])
def test_synth_mcx_n_dirty_i15_basic(num_ctrl):
    qc = synth_mcx_n_dirty_i15(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits >= num_ctrl + 1


@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_synth_mcx_n_dirty_i15_relative_phase(num_ctrl):
    qc = synth_mcx_n_dirty_i15(num_ctrl, relative_phase=True)
    assert isinstance(qc, QuantumCircuit)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_synth_mcx_n_dirty_i15_action_only(num_ctrl):
    qc = synth_mcx_n_dirty_i15(num_ctrl, action_only=True)
    assert isinstance(qc, QuantumCircuit)


def test_synth_mcx_n_dirty_i15_negative():
    with pytest.raises(QiskitError):
        synth_mcx_n_dirty_i15(-1)


# ---------------------------------------------------------------------------
# synth_mcx_n_clean_m15
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctrl", [0, 1, 2])
def test_synth_mcx_n_clean_m15_special(num_ctrl):
    qc = synth_mcx_n_clean_m15(num_ctrl)
    ref = _synth_mcx_special_cases(num_ctrl)
    assert Operator(qc) == Operator(ref)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_synth_mcx_n_clean_m15_equivalent(num_ctrl):
    qc = synth_mcx_n_clean_m15(num_ctrl)
    # num_qubits = 2 * num_ctrl - 1, so num_ancillas = num_ctrl - 2
    num_ancillas = num_ctrl - 2
    assert qc.num_qubits == 2 * num_ctrl - 1
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas)


def test_synth_mcx_n_clean_m15_negative():
    with pytest.raises(QiskitError):
        synth_mcx_n_clean_m15(-1)


# ---------------------------------------------------------------------------
# synth_mcx_1_clean_b95
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctrl", [0, 1, 2])
def test_synth_mcx_1_clean_b95_special(num_ctrl):
    qc = synth_mcx_1_clean_b95(num_ctrl)
    ref = _synth_mcx_special_cases(num_ctrl)
    assert Operator(qc) == Operator(ref)


def test_synth_mcx_1_clean_b95_three():
    qc = synth_mcx_1_clean_b95(3)
    assert Operator(qc) == Operator(synth_c3x())


def test_synth_mcx_1_clean_b95_four():
    qc = synth_mcx_1_clean_b95(4)
    assert Operator(qc) == Operator(synth_c4x())


@pytest.mark.parametrize("num_ctrl", [5, 6, 7])
def test_synth_mcx_1_clean_b95_equivalent(num_ctrl):
    qc = synth_mcx_1_clean_b95(num_ctrl)
    assert qc.num_qubits == num_ctrl + 2
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas=1)


def test_synth_mcx_1_clean_b95_negative():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-1)


# ---------------------------------------------------------------------------
# synth_mcx_gray_code
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctrl", [0, 1, 2])
def test_synth_mcx_gray_code_special(num_ctrl):
    qc = synth_mcx_gray_code(num_ctrl)
    ref = _synth_mcx_special_cases(num_ctrl)
    assert Operator(qc) == Operator(ref)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_synth_mcx_gray_code_equivalent(num_ctrl):
    qc = synth_mcx_gray_code(num_ctrl)
    assert qc.num_qubits == num_ctrl + 1
    _assert_mcx_equivalent(qc, num_ctrl)


def test_synth_mcx_gray_code_negative():
    with pytest.raises(QiskitError):
        synth_mcx_gray_code(-1)


# ---------------------------------------------------------------------------
# synth_mcx_noaux_v24 / hp24
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctrl", [0, 1, 2, 3, 4, 5])
def test_synth_mcx_noaux_v24(num_ctrl):
    qc = synth_mcx_noaux_v24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1
    _assert_mcx_equivalent(qc, num_ctrl)


def test_synth_mcx_noaux_v24_negative():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_v24(-1)


@pytest.mark.parametrize("num_ctrl", [0, 1, 2, 3, 4, 5])
def test_synth_mcx_noaux_hp24(num_ctrl):
    qc = synth_mcx_noaux_hp24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1
    _assert_mcx_equivalent(qc, num_ctrl)


def test_synth_mcx_noaux_hp24_negative():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_hp24(-1)


# ---------------------------------------------------------------------------
# _n_parallel_ccx_x
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3])
def test_n_parallel_ccx_x_apply_x(n):
    qc = _n_parallel_ccx_x(n, apply_x=True)
    assert qc.num_qubits == 3 * n
    # rccx differs from ccx by a relative phase, so check action on basis states.
    _assert_ccx_action(qc, n)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_n_parallel_ccx_x_no_apply_x(n):
    qc = _n_parallel_ccx_x(n, apply_x=False)
    assert qc.num_qubits == 3 * n
    _assert_ccx_action(qc, n)


# ---------------------------------------------------------------------------
# _linear_depth_ladder_ops
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ladder_qubits", [3, 4, 5, 6])
def test_linear_depth_ladder_ops_returns(num_ladder_qubits):
    qc, final_ctrl = _linear_depth_ladder_ops(num_ladder_qubits)
    assert isinstance(qc, QuantumCircuit)
    assert isinstance(final_ctrl, int)
    assert qc.num_qubits == num_ladder_qubits + 1


def test_linear_depth_ladder_ops_too_small():
    with pytest.raises(QiskitError):
        _linear_depth_ladder_ops(2)


# ---------------------------------------------------------------------------
# synth_mcx_1_kg24 / clean / dirty
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctrl", [0, 1, 2])
def test_synth_mcx_1_kg24_special(num_ctrl):
    qc = synth_mcx_1_kg24(num_ctrl)
    ref = _synth_mcx_special_cases(num_ctrl)
    assert Operator(qc) == Operator(ref)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5, 6])
def test_synth_mcx_1_kg24_clean_equivalent(num_ctrl):
    qc = synth_mcx_1_kg24(num_ctrl, clean=True)
    assert qc.num_qubits == num_ctrl + 2
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas=1)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5, 6])
def test_synth_mcx_1_kg24_dirty_equivalent(num_ctrl):
    qc = synth_mcx_1_kg24(num_ctrl, clean=False)
    assert qc.num_qubits == num_ctrl + 2
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas=1)


def test_synth_mcx_1_kg24_negative():
    with pytest.raises(QiskitError):
        synth_mcx_1_kg24(-1)


@pytest.mark.parametrize("num_ctrl", [0, 1, 2])
def test_synth_mcx_1_clean_kg24_special(num_ctrl):
    qc = synth_mcx_1_clean_kg24(num_ctrl)
    ref = _synth_mcx_special_cases(num_ctrl)
    assert Operator(qc) == Operator(ref)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_synth_mcx_1_clean_kg24_equivalent(num_ctrl):
    qc = synth_mcx_1_clean_kg24(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas=1)


def test_synth_mcx_1_clean_kg24_negative():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_kg24(-1)


@pytest.mark.parametrize("num_ctrl", [0, 1, 2])
def test_synth_mcx_1_dirty_kg24_special(num_ctrl):
    qc = synth_mcx_1_dirty_kg24(num_ctrl)
    ref = _synth_mcx_special_cases(num_ctrl)
    assert Operator(qc) == Operator(ref)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_synth_mcx_1_dirty_kg24_equivalent(num_ctrl):
    qc = synth_mcx_1_dirty_kg24(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas=1)


def test_synth_mcx_1_dirty_kg24_negative():
    with pytest.raises(QiskitError):
        synth_mcx_1_dirty_kg24(-1)


# ---------------------------------------------------------------------------
# _build_logn_depth_ccx_ladder
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctrl", [3, 4, 5, 6, 7])
def test_build_logn_depth_ccx_ladder_returns(num_ctrl):
    qc, final_ctrls = _build_logn_depth_ccx_ladder(num_ctrl, list(range(num_ctrl)))
    assert isinstance(qc, QuantumCircuit)
    assert isinstance(final_ctrls, list)
    assert qc.num_qubits == num_ctrl + 1


@pytest.mark.parametrize("num_ctrl", [3, 4, 5, 6])
def test_build_logn_depth_ccx_ladder_skip_cond_clean(num_ctrl):
    qc, final_ctrls = _build_logn_depth_ccx_ladder(
        num_ctrl, list(range(num_ctrl)), skip_cond_clean=True
    )
    assert isinstance(qc, QuantumCircuit)
    assert isinstance(final_ctrls, list)


# ---------------------------------------------------------------------------
# synth_mcx_2_kg24 / clean / dirty
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctrl", [0, 1, 2])
def test_synth_mcx_2_kg24_special(num_ctrl):
    qc = synth_mcx_2_kg24(num_ctrl)
    ref = _synth_mcx_special_cases(num_ctrl)
    assert Operator(qc) == Operator(ref)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5, 6])
def test_synth_mcx_2_kg24_clean_equivalent(num_ctrl):
    qc = synth_mcx_2_kg24(num_ctrl, clean=True)
    assert qc.num_qubits == num_ctrl + 3
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas=2)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5, 6])
def test_synth_mcx_2_kg24_dirty_equivalent(num_ctrl):
    qc = synth_mcx_2_kg24(num_ctrl, clean=False)
    assert qc.num_qubits == num_ctrl + 3
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas=2)


def test_synth_mcx_2_kg24_negative():
    with pytest.raises(QiskitError):
        synth_mcx_2_kg24(-1)


@pytest.mark.parametrize("num_ctrl", [0, 1, 2])
def test_synth_mcx_2_clean_kg24_special(num_ctrl):
    qc = synth_mcx_2_clean_kg24(num_ctrl)
    ref = _synth_mcx_special_cases(num_ctrl)
    assert Operator(qc) == Operator(ref)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_synth_mcx_2_clean_kg24_equivalent(num_ctrl):
    qc = synth_mcx_2_clean_kg24(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas=2)


def test_synth_mcx_2_clean_kg24_negative():
    with pytest.raises(QiskitError):
        synth_mcx_2_clean_kg24(-1)


@pytest.mark.parametrize("num_ctrl", [0, 1, 2])
def test_synth_mcx_2_dirty_kg24_special(num_ctrl):
    qc = synth_mcx_2_dirty_kg24(num_ctrl)
    ref = _synth_mcx_special_cases(num_ctrl)
    assert Operator(qc) == Operator(ref)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_synth_mcx_2_dirty_kg24_equivalent(num_ctrl):
    qc = synth_mcx_2_dirty_kg24(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl, num_ancillas=2)


def test_synth_mcx_2_dirty_kg24_negative():
    with pytest.raises(QiskitError):
        synth_mcx_2_dirty_kg24(-1)


# ---------------------------------------------------------------------------
# synth_c3x / synth_c4x
# ---------------------------------------------------------------------------

def test_synth_c3x():
    qc = synth_c3x()
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 5
    ref = QuantumCircuit(5)
    ref.mcx([0, 1, 2, 3], 4)
    assert Operator(qc) == Operator(ref)


def test_synth_c4x():
    qc = synth_c4x()
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 6
    ref = QuantumCircuit(6)
    ref.mcx([0, 1, 2, 3, 4], 5)
    assert Operator(qc) == Operator(ref)


# ---------------------------------------------------------------------------
# Cross-checks: all no-ancilla methods agree
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_noaux_methods_agree(num_ctrl):
    ref = _mcx_reference(num_ctrl)
    for fn in (synth_mcx_noaux_v24, synth_mcx_noaux_hp24, synth_mcx_gray_code):
        qc = fn(num_ctrl)
        assert Operator(qc) == Operator(ref), f"{fn.__name__} mismatch for {num_ctrl}"


# ---------------------------------------------------------------------------
# Statevector sanity check for a specific case
# ---------------------------------------------------------------------------

def test_mcx_statevector_all_ones():
    num_ctrl = 4
    qc = synth_mcx_noaux_v24(num_ctrl)
    # Prepare all controls in |1>, target in |0>
    init = QuantumCircuit(num_ctrl + 1)
    for i in range(num_ctrl):
        init.x(i)
    init.compose(qc, inplace=True)
    sv = Statevector(init)
    # Target should be |1>, controls |1>
    expected_index = (1 << (num_ctrl + 1)) - 1
    assert np.isclose(abs(sv.data[expected_index]), 1.0)


def test_mcx_statevector_not_all_ones():
    num_ctrl = 4
    qc = synth_mcx_noaux_v24(num_ctrl)
    # Prepare all controls in |1> except one, target in |0>
    init = QuantumCircuit(num_ctrl + 1)
    for i in range(num_ctrl - 1):
        init.x(i)
    init.compose(qc, inplace=True)
    sv = Statevector(init)
    # Target should remain |0>
    expected_index = (1 << (num_ctrl - 1)) - 1
    assert np.isclose(abs(sv.data[expected_index]), 1.0)