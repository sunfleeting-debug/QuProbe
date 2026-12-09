"""Deterministic pytest suite for ``qiskit.synthesis.multi_controlled.mcx_synthesis``.

The suite imports symbols from the *installed* package (never from the read-only
reference copy) and checks unitary semantics, qubit counts, structural invariants,
error handling and the internal helpers.
"""

from __future__ import annotations

import numpy as np
import pytest

from qiskit import AncillaRegister, QuantumCircuit
from qiskit.circuit.library import CCXGate, CXGate, MCXGate, XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector

import qiskit.synthesis.multi_controlled.mcx_synthesis as mcx

ATOL = 1e-8


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _toffoli_count(circ: QuantumCircuit) -> int:
    ops = circ.count_ops()
    return ops.get("rccx", 0) + ops.get("ccx", 0)


def _mcx_operator_data(num_ctrl: int, num_qubits: int) -> np.ndarray:
    """Dense matrix of an MCX on the lowest ``num_ctrl + 1`` qubits."""
    qc = QuantumCircuit(num_qubits)
    qc.append(MCXGate(num_ctrl), list(range(num_ctrl + 1)))
    return Operator(qc).data


def _expected_mcx_circuit(num_ctrl: int, num_qubits: int) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits)
    qc.append(MCXGate(num_ctrl), list(range(num_ctrl + 1)))
    return qc


def assert_exact_mcx(circ: QuantumCircuit, num_ctrl: int) -> None:
    """Assert the full unitary equals MCX (identity on every extra qubit)."""
    assert isinstance(circ, QuantumCircuit)
    data = Operator(circ).data
    expected = _mcx_operator_data(num_ctrl, circ.num_qubits)
    np.testing.assert_allclose(
        data,
        expected,
        atol=ATOL,
        err_msg=f"{circ.name!r} is not exactly MCX({num_ctrl}) on {circ.num_qubits} qubits",
    )


def assert_clean_subspace_mcx(circ: QuantumCircuit, num_ctrl: int) -> None:
    """Assert correctness on the subspace where every ancilla is |0>.

    The ancillas must be returned to |0> and no relative phase may be picked up.
    """
    n = circ.num_qubits
    ancillas = list(range(num_ctrl + 1, n))
    expected_circuit = _expected_mcx_circuit(num_ctrl, n)
    for basis in range(2 ** (num_ctrl + 1)):
        state = Statevector.from_int(basis, 2**n)
        out = state.evolve(circ)
        expected = state.evolve(expected_circuit)
        np.testing.assert_allclose(
            out.data,
            expected.data,
            atol=ATOL,
            err_msg=f"clean-subspace failure for input {basis} of {circ.name!r}",
        )
        if ancillas:
            zero_prob = out.probabilities(ancillas)[0]
            assert abs(zero_prob - 1.0) < ATOL, "ancilla was not restored to |0>"


def _sample_ctrl_targets(num_ctrl: int, limit: int = 24) -> list[int]:
    """Deterministically sample control/target patterns (fixed RNG seed)."""
    total = 2 ** (num_ctrl + 1)
    if total <= limit:
        return list(range(total))
    all_ones = (1 << num_ctrl) - 1
    mandatory = {0, all_ones, (1 << (num_ctrl + 1)) - 1}
    for i in range(num_ctrl):
        mandatory.add(all_ones & ~(1 << i))
    rng = np.random.default_rng(20240924)
    extra = rng.choice(total, size=max(0, limit - len(mandatory)), replace=False)
    return sorted(mandatory | {int(value) for value in extra})


def assert_mcx_permutation(
    circ: QuantumCircuit,
    num_ctrl: int,
    ancilla_states: tuple[int, ...] = (0,),
    ctrl_targets: list[int] | None = None,
) -> None:
    """Assert the target flips iff all controls are 1, ancillas preserved exactly."""
    n = circ.num_qubits
    n_anc = n - num_ctrl - 1
    all_ones = (1 << num_ctrl) - 1
    if ctrl_targets is None:
        ctrl_targets = list(range(2 ** (num_ctrl + 1)))
    for anc in ancilla_states:
        assert 0 <= anc < 2**n_anc
        for ctrl_target in ctrl_targets:
            controls = ctrl_target & all_ones
            target = (ctrl_target >> num_ctrl) & 1
            new_target = 1 - target if controls == all_ones else target
            new_ctrl_target = controls | (new_target << num_ctrl)
            init = ctrl_target | (anc << (num_ctrl + 1))
            expected = new_ctrl_target | (anc << (num_ctrl + 1))
            out = Statevector.from_int(init, 2**n).evolve(circ)
            expected_state = Statevector.from_int(expected, 2**n)
            np.testing.assert_allclose(
                out.data,
                expected_state.data,
                atol=ATOL,
                err_msg=(
                    f"permutation failure for {circ.name!r} input={ctrl_target} anc={anc}"
                ),
            )


def assert_control_target_action(
    circ: QuantumCircuit, num_ctrl: int, ancilla_zero_only: bool = True
) -> None:
    """Assert controls are preserved and the target flips iff all controls are 1.

    This ignores the final state of the ancillary qubits, so it is also valid for
    the "action only" variants of the synthesis.
    """
    n = circ.num_qubits
    all_ones = (1 << num_ctrl) - 1
    for ctrl_target in range(2 ** (num_ctrl + 1)):
        controls = ctrl_target & all_ones
        target = (ctrl_target >> num_ctrl) & 1
        new_target = 1 - target if controls == all_ones else target
        init = ctrl_target  # ancillas in |0>
        out = Statevector.from_int(init, 2**n).evolve(circ)
        assert out.probabilities([num_ctrl])[new_target] == pytest.approx(1.0, abs=ATOL)
        assert out.probabilities(list(range(num_ctrl)))[controls] == pytest.approx(
            1.0, abs=ATOL
        )


ALL_PUBLIC_SYNTHESIS = [
    mcx.synth_mcx_n_dirty_i15,
    mcx.synth_mcx_n_clean_m15,
    mcx.synth_mcx_1_clean_b95,
    mcx.synth_mcx_gray_code,
    mcx.synth_mcx_noaux_v24,
    mcx.synth_mcx_noaux_hp24,
    mcx.synth_mcx_1_kg24,
    mcx.synth_mcx_1_clean_kg24,
    mcx.synth_mcx_1_dirty_kg24,
    mcx.synth_mcx_2_kg24,
    mcx.synth_mcx_2_clean_kg24,
    mcx.synth_mcx_2_dirty_kg24,
]

SPECIAL_CASE_SYNTHESIS = [
    mcx.synth_mcx_n_clean_m15,
    mcx.synth_mcx_1_clean_b95,
    mcx.synth_mcx_gray_code,
    mcx.synth_mcx_1_kg24,
    mcx.synth_mcx_1_clean_kg24,
    mcx.synth_mcx_1_dirty_kg24,
    mcx.synth_mcx_2_kg24,
    mcx.synth_mcx_2_clean_kg24,
    mcx.synth_mcx_2_dirty_kg24,
]


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------
def test_module_exposes_expected_symbols():
    expected = {
        "synth_mcx_n_dirty_i15",
        "synth_mcx_n_clean_m15",
        "synth_mcx_1_clean_b95",
        "synth_mcx_gray_code",
        "synth_mcx_noaux_v24",
        "synth_mcx_noaux_hp24",
        "synth_mcx_1_kg24",
        "synth_mcx_1_clean_kg24",
        "synth_mcx_1_dirty_kg24",
        "synth_mcx_2_kg24",
        "synth_mcx_2_clean_kg24",
        "synth_mcx_2_dirty_kg24",
        "synth_c3x",
        "synth_c4x",
        "_synth_mcx_special_cases",
        "_n_parallel_ccx_x",
        "_linear_depth_ladder_ops",
        "_build_logn_depth_ccx_ladder",
    }
    missing = {name for name in expected if not hasattr(mcx, name)}
    assert missing == set()


# ---------------------------------------------------------------------------
# error handling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fn", ALL_PUBLIC_SYNTHESIS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("num_ctrl", [-1, -2, -17])
def test_negative_controls_raise_qiskit_error(fn, num_ctrl):
    with pytest.raises(QiskitError) as excinfo:
        fn(num_ctrl)
    # the message identifies the offending function
    assert fn.__name__ in str(excinfo.value)


@pytest.mark.parametrize("fn", ALL_PUBLIC_SYNTHESIS, ids=lambda f: f.__name__)
def test_zero_controls_is_single_x(fn):
    circ = fn(0)
    assert circ.num_qubits == 1
    assert dict(circ.count_ops()) == {"x": 1}
    assert_exact_mcx(circ, 0)


def test_special_cases_helper_rejects_large_and_negative():
    for bad in (-1, 3, 4, 100):
        with pytest.raises(QiskitError) as excinfo:
            mcx._synth_mcx_special_cases(bad)
        assert "only 0, 1, or 2 controls" in str(excinfo.value)


@pytest.mark.parametrize(
    "num_ctrl,gate,ops",
    [
        (0, XGate(), {"x": 1}),
        (1, CXGate(), {"cx": 1}),
        (2, CCXGate(), {"ccx": 1}),
    ],
)
def test_special_cases_helper_values(num_ctrl, gate, ops):
    circ = mcx._synth_mcx_special_cases(num_ctrl)
    assert circ.num_qubits == num_ctrl + 1
    assert dict(circ.count_ops()) == ops
    expected = QuantumCircuit(num_ctrl + 1)
    expected.append(gate, list(range(num_ctrl + 1)))
    np.testing.assert_allclose(Operator(circ).data, Operator(expected).data, atol=ATOL)


@pytest.mark.parametrize(
    "fn", SPECIAL_CASE_SYNTHESIS, ids=lambda f: f.__name__
)
@pytest.mark.parametrize(
    "num_ctrl,gate,ops",
    [
        (0, XGate(), {"x": 1}),
        (1, CXGate(), {"cx": 1}),
        (2, CCXGate(), {"ccx": 1}),
    ],
)
def test_small_controls_return_plain_gates(fn, num_ctrl, gate, ops):
    circ = fn(num_ctrl)
    assert circ.num_qubits == num_ctrl + 1
    assert dict(circ.count_ops()) == ops
    assert_exact_mcx(circ, num_ctrl)


# ---------------------------------------------------------------------------
# auxiliary-qubit-free syntheses
# ---------------------------------------------------------------------------
NO_ANCILLA = [
    mcx.synth_mcx_gray_code,
    mcx.synth_mcx_noaux_v24,
    mcx.synth_mcx_noaux_hp24,
]


@pytest.mark.parametrize("fn", NO_ANCILLA, ids=lambda f: f.__name__)
@pytest.mark.parametrize("num_ctrl", list(range(0, 7)))
def test_no_ancilla_qubit_count_and_exactness(fn, num_ctrl):
    circ = fn(num_ctrl)
    assert circ.num_qubits == num_ctrl + 1
    assert circ.num_clbits == 0
    assert_exact_mcx(circ, num_ctrl)


@pytest.mark.parametrize("fn", NO_ANCILLA, ids=lambda f: f.__name__)
@pytest.mark.parametrize("num_ctrl", [7, 8])
def test_no_ancilla_large_control_permutation(fn, num_ctrl):
    circ = fn(num_ctrl)
    assert circ.num_qubits == num_ctrl + 1
    assert_mcx_permutation(
        circ, num_ctrl, ctrl_targets=_sample_ctrl_targets(num_ctrl, limit=24)
    )


def test_synth_c3x_is_exact_three_controlled_x():
    circ = mcx.synth_c3x()
    assert circ.num_qubits == 4
    assert circ.num_clbits == 0
    assert_exact_mcx(circ, 3)


def test_synth_c4x_is_exact_four_controlled_x():
    circ = mcx.synth_c4x()
    assert circ.num_qubits == 5
    assert circ.num_clbits == 0
    assert_exact_mcx(circ, 4)


def test_gray_code_gate_counts_are_exponential():
    for num_ctrl in (3, 4, 5, 6):
        ops = mcx.synth_mcx_gray_code(num_ctrl).count_ops()
        assert ops.get("h", 0) == 2
        assert ops.get("cu1", 0) == 2**num_ctrl - 1
        assert ops.get("cx", 0) == 2**num_ctrl - 2


# ---------------------------------------------------------------------------
# clean-ancilla syntheses
# ---------------------------------------------------------------------------
def test_clean_m15_qubit_counts_and_semantics():
    for num_ctrl in range(0, 7):
        circ = mcx.synth_mcx_n_clean_m15(num_ctrl)
        expected_qubits = num_ctrl + 1 if num_ctrl <= 2 else 2 * num_ctrl - 1
        assert circ.num_qubits == expected_qubits
        assert_clean_subspace_mcx(circ, num_ctrl)


def test_b95_qubit_counts_and_semantics():
    for num_ctrl in range(0, 7):
        circ = mcx.synth_mcx_1_clean_b95(num_ctrl)
        # k = 3, 4 delegate to the efficient c3x / c4x (k + 1 qubits)
        expected_qubits = num_ctrl + 1 if num_ctrl <= 4 else num_ctrl + 2
        assert circ.num_qubits == expected_qubits
        assert_clean_subspace_mcx(circ, num_ctrl)


@pytest.mark.parametrize("num_ctrl", [3, 4])
def test_b95_small_cases_reuse_c3x_c4x(num_ctrl):
    circ = mcx.synth_mcx_1_clean_b95(num_ctrl)
    reference = mcx.synth_c3x() if num_ctrl == 3 else mcx.synth_c4x()
    np.testing.assert_allclose(Operator(circ).data, Operator(reference).data, atol=ATOL)


def test_one_clean_kg24_qubit_counts_and_semantics():
    for num_ctrl in range(0, 7):
        circ = mcx.synth_mcx_1_clean_kg24(num_ctrl)
        expected_qubits = num_ctrl + 1 if num_ctrl <= 2 else num_ctrl + 2
        assert circ.num_qubits == expected_qubits
        assert_clean_subspace_mcx(circ, num_ctrl)


def test_two_clean_kg24_qubit_counts_and_semantics():
    for num_ctrl in range(0, 7):
        circ = mcx.synth_mcx_2_clean_kg24(num_ctrl)
        expected_qubits = num_ctrl + 1 if num_ctrl <= 2 else num_ctrl + 3
        assert circ.num_qubits == expected_qubits
        assert_clean_subspace_mcx(circ, num_ctrl)


@pytest.mark.parametrize("num_ctrl", [3, 5, 7])
def test_kg24_clean_toffoli_counts(num_ctrl):
    for fn in (mcx.synth_mcx_1_clean_kg24, mcx.synth_mcx_2_clean_kg24):
        ops = fn(num_ctrl).count_ops()
        toffolis = ops.get("rccx", 0) + ops.get("ccx", 0)
        assert toffolis == 2 * num_ctrl - 3


# ---------------------------------------------------------------------------
# dirty-ancilla syntheses
# ---------------------------------------------------------------------------
def test_dirty_i15_qubit_counts():
    for num_ctrl in range(0, 8):
        for relative_phase in (False, True):
            for action_only in (False, True):
                circ = mcx.synth_mcx_n_dirty_i15(
                    num_ctrl, relative_phase=relative_phase, action_only=action_only
                )
                if num_ctrl <= 2:
                    expected = num_ctrl + 1
                elif num_ctrl == 3 and not relative_phase:
                    expected = 4
                else:
                    expected = 2 * num_ctrl - 1
                assert circ.num_qubits == expected, (
                    num_ctrl,
                    relative_phase,
                    action_only,
                )


def test_dirty_i15_default_is_exact_on_all_ancilla_states():
    for num_ctrl in range(0, 6):
        circ = mcx.synth_mcx_n_dirty_i15(num_ctrl)
        if circ.num_qubits <= 9:
            assert_exact_mcx(circ, num_ctrl)
        n_anc = circ.num_qubits - num_ctrl - 1
        ancilla_states = (0, (2**n_anc - 1) if n_anc else 0)
        assert_mcx_permutation(circ, num_ctrl, ancilla_states)


def test_dirty_i15_cx_count_within_documented_bound():
    for num_ctrl in range(4, 8):
        circ = mcx.synth_mcx_n_dirty_i15(num_ctrl)
        assert circ.count_ops().get("cx", 0) <= 8 * num_ctrl - 6


def test_dirty_i15_small_three_controls_matches_c3x():
    circ = mcx.synth_mcx_n_dirty_i15(3)
    np.testing.assert_allclose(Operator(circ).data, Operator(mcx.synth_c3x()).data, atol=ATOL)


def test_dirty_i15_relative_phase_is_diagonal():
    fourth_roots = np.array([1, -1, 1j, -1j])
    for num_ctrl in (2, 3, 4, 5):
        circ = mcx.synth_mcx_n_dirty_i15(num_ctrl, relative_phase=True)
        data = Operator(circ).data
        expected = _mcx_operator_data(num_ctrl, circ.num_qubits)
        difference = data @ expected.conj().T
        diag = np.diag(difference)
        off_diagonal = difference - np.diag(diag)
        np.testing.assert_allclose(off_diagonal, np.zeros_like(off_diagonal), atol=ATOL)
        np.testing.assert_allclose(np.abs(diag), np.ones_like(np.abs(diag)), atol=ATOL)
        # every relative phase is a fourth root of unity
        distances = np.abs(diag[:, None] - fourth_roots[None, :])
        np.testing.assert_allclose(distances.min(axis=1), np.zeros_like(diag.real), atol=ATOL)


def test_dirty_i15_relative_phase_is_exact_for_tiny_controls():
    for num_ctrl in (0, 1, 2):
        circ = mcx.synth_mcx_n_dirty_i15(num_ctrl, relative_phase=True)
        assert_exact_mcx(circ, num_ctrl)


def test_dirty_i15_action_only_control_target_action():
    for num_ctrl in (0, 1, 2, 3, 4, 5):
        circ = mcx.synth_mcx_n_dirty_i15(num_ctrl, action_only=True)
        assert circ.num_clbits == 0
        assert_control_target_action(circ, num_ctrl)


def test_dirty_i15_action_only_is_not_the_full_mcx_for_large_controls():
    for num_ctrl in (4, 5):
        circ = mcx.synth_mcx_n_dirty_i15(num_ctrl, action_only=True)
        assert Operator(circ).is_unitary()
        expected = _mcx_operator_data(num_ctrl, circ.num_qubits)
        assert not np.allclose(Operator(circ).data, expected, atol=ATOL)


def test_dirty_i15_options_reduce_cx_count():
    for num_ctrl in (4, 5, 6):
        default_cx = mcx.synth_mcx_n_dirty_i15(num_ctrl).count_ops().get("cx", 0)
        relative_cx = mcx.synth_mcx_n_dirty_i15(
            num_ctrl, relative_phase=True
        ).count_ops().get("cx", 0)
        action_cx = mcx.synth_mcx_n_dirty_i15(num_ctrl, action_only=True).count_ops().get(
            "cx", 0
        )
        assert relative_cx <= default_cx
        assert action_cx <= default_cx


@pytest.mark.parametrize(
    "fn,extra_qubits",
    [
        (mcx.synth_mcx_1_dirty_kg24, 1),
        (mcx.synth_mcx_2_dirty_kg24, 2),
    ],
    ids=["one_dirty", "two_dirty"],
)
def test_dirty_kg24_qubit_counts_and_exactness(fn, extra_qubits):
    for num_ctrl in range(0, 7):
        circ = fn(num_ctrl)
        expected_qubits = (
            num_ctrl + 1 if num_ctrl <= 2 else num_ctrl + 1 + extra_qubits
        )
        assert circ.num_qubits == expected_qubits
        if circ.num_qubits <= 9:
            assert_exact_mcx(circ, num_ctrl)
        n_anc = circ.num_qubits - num_ctrl - 1
        ancilla_states = (0, 1 % (2**n_anc), 2**n_anc - 1)
        assert_mcx_permutation(circ, num_ctrl, tuple(sorted(set(ancilla_states))))


@pytest.mark.parametrize(
    "fn",
    [mcx.synth_mcx_1_dirty_kg24, mcx.synth_mcx_2_dirty_kg24],
    ids=lambda f: f.__name__,
)
@pytest.mark.parametrize("num_ctrl", [3, 4, 6])
def test_dirty_kg24_toffoli_counts(fn, num_ctrl):
    ops = fn(num_ctrl).count_ops()
    toffolis = ops.get("rccx", 0) + ops.get("ccx", 0)
    assert toffolis == 4 * num_ctrl - 8


# ---------------------------------------------------------------------------
# kg24 wrappers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_ctrl", list(range(0, 7)))
def test_one_kg24_wrapper_dispatch(num_ctrl):
    clean = mcx.synth_mcx_1_kg24(num_ctrl, clean=True)
    dirty = mcx.synth_mcx_1_kg24(num_ctrl, clean=False)
    np.testing.assert_allclose(
        Operator(clean).data, Operator(mcx.synth_mcx_1_clean_kg24(num_ctrl)).data, atol=ATOL
    )
    np.testing.assert_allclose(
        Operator(dirty).data, Operator(mcx.synth_mcx_1_dirty_kg24(num_ctrl)).data, atol=ATOL
    )


@pytest.mark.parametrize("num_ctrl", list(range(0, 7)))
def test_two_kg24_wrapper_dispatch(num_ctrl):
    clean = mcx.synth_mcx_2_kg24(num_ctrl, clean=True)
    dirty = mcx.synth_mcx_2_kg24(num_ctrl, clean=False)
    np.testing.assert_allclose(
        Operator(clean).data, Operator(mcx.synth_mcx_2_clean_kg24(num_ctrl)).data, atol=ATOL
    )
    np.testing.assert_allclose(
        Operator(dirty).data, Operator(mcx.synth_mcx_2_dirty_kg24(num_ctrl)).data, atol=ATOL
    )


def test_kg24_clean_default_is_true():
    a = mcx.synth_mcx_1_kg24(4)
    b = mcx.synth_mcx_1_kg24(4, clean=True)
    np.testing.assert_allclose(Operator(a).data, Operator(b).data, atol=ATOL)


@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
def test_kg24_register_structure(num_ctrl):
    linear = mcx.synth_mcx_1_kg24(num_ctrl)
    assert [reg.name for reg in linear.qregs] == ["ctrl", "targ", "anc"]
    assert isinstance(linear.qregs[2], AncillaRegister)
    assert linear.name == "mcx_linear_depth"

    logn = mcx.synth_mcx_2_kg24(num_ctrl)
    assert [reg.name for reg in logn.qregs] == ["ctrl", "targ", "anc"]
    assert isinstance(logn.qregs[2], AncillaRegister)
    assert logn.name == "mcx_logn_depth"


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("apply_x", [True, False])
def test_n_parallel_ccx_x_structure(n, apply_x):
    circ = mcx._n_parallel_ccx_x(n, apply_x=apply_x)
    assert circ.num_qubits == 3 * n
    assert circ.name == f"ccxn_{n}"
    ops = circ.count_ops()
    assert ops.get("rccx", 0) == n
    assert ops.get("x", 0) == (n if apply_x else 0)


def test_n_parallel_ccx_x_default_applies_x():
    with_x = mcx._n_parallel_ccx_x(3)
    without_x = mcx._n_parallel_ccx_x(3, apply_x=False)
    assert with_x.count_ops().get("x", 0) == 3
    assert without_x.count_ops().get("x", 0) == 0


def test_n_parallel_ccx_x_zero_qubits_is_invalid():
    with pytest.raises(Exception):
        mcx._n_parallel_ccx_x(0)


@pytest.mark.parametrize("num_ladder_qubits", [0, 1, 2])
def test_linear_depth_ladder_ops_rejects_small_inputs(num_ladder_qubits):
    with pytest.raises(QiskitError) as excinfo:
        mcx._linear_depth_ladder_ops(num_ladder_qubits)
    assert "n_ctrls >= 3" in str(excinfo.value)


@pytest.mark.parametrize("num_ladder_qubits", [3, 4, 5, 6, 7, 8])
def test_linear_depth_ladder_ops_structure(num_ladder_qubits):
    circ, final_ctrl = mcx._linear_depth_ladder_ops(num_ladder_qubits)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == num_ladder_qubits + 1
    assert final_ctrl == max(0, 5 - num_ladder_qubits)
    assert 0 <= final_ctrl < circ.num_qubits
    ops = circ.count_ops()
    assert ops.get("rccx", 0) == ops.get("x", 0)


@pytest.mark.parametrize("num_ladder_qubits", [3, 5, 8])
def test_linear_depth_ladder_ops_is_self_inverse(num_ladder_qubits):
    circ, _ = mcx._linear_depth_ladder_ops(num_ladder_qubits)
    combined = circ.compose(circ.inverse())
    n = combined.num_qubits
    np.testing.assert_allclose(Operator(combined).data, np.eye(2**n), atol=ATOL)


@pytest.mark.parametrize("num_ctrl", [2, 3, 4, 5, 6, 7, 8])
def test_build_logn_depth_ccx_ladder_structure(num_ctrl):
    ctrls = list(range(num_ctrl))
    ancilla_idx = num_ctrl
    circ, final_ctrls = mcx._build_logn_depth_ccx_ladder(ancilla_idx, ctrls)
    assert circ.num_qubits == len(ctrls) + 1
    assert isinstance(final_ctrls, list)
    assert final_ctrls == sorted(final_ctrls)
    assert ancilla_idx not in final_ctrls
    assert all(0 <= idx < num_ctrl for idx in final_ctrls)
    # exactly one ancilla index is reserved at the end of the returned list
    assert mcx._build_logn_depth_ccx_ladder(ancilla_idx, ctrls)[1] == final_ctrls


def test_build_logn_depth_ccx_ladder_two_controls():
    circ, final_ctrls = mcx._build_logn_depth_ccx_ladder(2, [0, 1])
    assert circ.num_qubits == 3
    assert final_ctrls == []
    assert circ.count_ops().get("rccx", 0) == 1


def test_build_logn_depth_ccx_ladder_skip_cond_clean_needs_no_first_rccx():
    with_first, final_with = mcx._build_logn_depth_ccx_ladder(3, [0, 1, 2])
    without_first, final_without = mcx._build_logn_depth_ccx_ladder(
        3, [0, 1, 2], skip_cond_clean=True
    )
    assert with_first.count_ops().get("rccx", 0) >= 1
    assert without_first.count_ops().get("rccx", 0) == 0
    assert final_with == final_without == [2]


# ---------------------------------------------------------------------------
# cross-cutting invariants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fn", ALL_PUBLIC_SYNTHESIS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("num_ctrl", [3, 5])
def test_no_measurements_or_classical_bits(fn, num_ctrl):
    circ = fn(num_ctrl)
    assert circ.num_clbits == 0
    assert "measure" not in circ.count_ops()
    assert "reset" not in circ.count_ops()


@pytest.mark.parametrize("fn", ALL_PUBLIC_SYNTHESIS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("num_ctrl", [3, 5])
def test_result_is_unitary(fn, num_ctrl):
    circ = fn(num_ctrl)
    assert Operator(circ).is_unitary()


@pytest.mark.parametrize("fn", ALL_PUBLIC_SYNTHESIS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("num_ctrl", [2, 4])
def test_repeated_calls_are_deterministic(fn, num_ctrl):
    first = fn(num_ctrl)
    second = fn(num_ctrl)
    assert first.num_qubits == second.num_qubits
    np.testing.assert_allclose(
        Operator(first).data, Operator(second).data, atol=0.0, rtol=0.0
    )


def test_gray_code_uses_named_register():
    assert [reg.name for reg in mcx.synth_mcx_gray_code(4).qregs] == ["q"]


def test_gray_code_unitary_is_mcx_up_to_global_phase_for_large_controls():
    for num_ctrl in (7,):
        circ = mcx.synth_mcx_gray_code(num_ctrl)
        assert Operator(circ).equiv(
            Operator(_expected_mcx_circuit(num_ctrl, circ.num_qubits))
        )
        assert_control_target_action(circ, num_ctrl)


@pytest.mark.parametrize(
    "fn", NO_ANCILLA, ids=lambda f: f.__name__
)
@pytest.mark.parametrize("num_ctrl", [3, 4, 5, 6])
def test_no_ancilla_variants_agree(fn, num_ctrl):
    reference = mcx.synth_mcx_gray_code(num_ctrl)
    circ = fn(num_ctrl)
    assert circ.num_qubits == reference.num_qubits
    np.testing.assert_allclose(Operator(circ).data, Operator(reference).data, atol=ATOL)


def test_clean_m15_toffoli_count():
    for num_ctrl in range(3, 9):
        assert _toffoli_count(mcx.synth_mcx_n_clean_m15(num_ctrl)) == 2 * num_ctrl - 3


def test_b95_cx_count_within_documented_bound():
    for num_ctrl in range(5, 9):
        cx = mcx.synth_mcx_1_clean_b95(num_ctrl).count_ops().get("cx", 0)
        assert cx <= 16 * num_ctrl - 24


def test_clean_circuits_are_only_valid_on_the_clean_ancilla_subspace():
    # clean-ancilla constructions need not implement MCX off the |0...0> ancilla
    # subspace, but they must do so on it.
    for fn in (mcx.synth_mcx_n_clean_m15, mcx.synth_mcx_1_clean_kg24):
        circ = fn(3)
        assert circ.num_qubits > 4
        expected = _mcx_operator_data(3, circ.num_qubits)
        assert not np.allclose(Operator(circ).data, expected, atol=ATOL)
        assert_clean_subspace_mcx(circ, 3)


@pytest.mark.parametrize(
    "fn", [mcx.synth_mcx_noaux_v24, mcx.synth_mcx_noaux_hp24], ids=lambda f: f.__name__
)
def test_noaux_circuits_have_no_named_registers(fn):
    # the accelerated implementations build circuits without named registers
    assert fn(4).qregs == []


# ---------------------------------------------------------------------------
# options, large instances and helper internals
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_ctrl", [3, 4, 5])
@pytest.mark.parametrize("relative_phase", [False, True])
@pytest.mark.parametrize("action_only", [False, True])
def test_dirty_i15_all_option_combinations_are_unitary(
    num_ctrl, relative_phase, action_only
):
    circ = mcx.synth_mcx_n_dirty_i15(
        num_ctrl, relative_phase=relative_phase, action_only=action_only
    )
    assert circ.num_clbits == 0
    assert Operator(circ).is_unitary()


@pytest.mark.parametrize("num_ctrl", [4, 5, 6])
def test_dirty_i15_action_only_leaves_ancillas_dirty(num_ctrl):
    circ = mcx.synth_mcx_n_dirty_i15(num_ctrl, action_only=True)
    n = circ.num_qubits
    ancillas = list(range(num_ctrl + 1, n))
    assert ancillas, "action-only is only meaningful with ancillas"
    # controls all 1, target 0: action is applied but ancillas are not restored
    state = Statevector.from_int((1 << num_ctrl) - 1, 2**n).evolve(circ)
    assert state.probabilities(ancillas)[0] < 1e-6
    assert state.probabilities([num_ctrl])[1] == pytest.approx(1.0, abs=ATOL)


def test_n_parallel_ccx_x_qubit_roles():
    for n in (1, 2, 3, 4):
        circ = mcx._n_parallel_ccx_x(n, apply_x=True)
        for instruction in circ.data:
            indices = [circ.find_bit(qubit).index for qubit in instruction.qubits]
            name = instruction.operation.name
            if name == "x":
                assert len(indices) == 1
                # the parallel X gates live on the third (target) register
                assert indices[0] // n == 2
            elif name == "rccx":
                assert len(indices) == 3
                base = indices[0]
                assert indices == [base, base + n, base + 2 * n]
            else:  # pragma: no cover - defensive
                raise AssertionError(f"unexpected gate {name!r}")


@pytest.mark.parametrize("num_ctrl", [10, 12])
def test_large_instance_qubit_counts(num_ctrl):
    assert mcx.synth_mcx_n_dirty_i15(num_ctrl).num_qubits == 2 * num_ctrl - 1
    assert mcx.synth_mcx_n_clean_m15(num_ctrl).num_qubits == 2 * num_ctrl - 1
    assert mcx.synth_mcx_1_clean_b95(num_ctrl).num_qubits == num_ctrl + 2
    assert mcx.synth_mcx_1_clean_kg24(num_ctrl).num_qubits == num_ctrl + 2
    assert mcx.synth_mcx_2_clean_kg24(num_ctrl).num_qubits == num_ctrl + 3
    for noaux in (mcx.synth_mcx_gray_code, mcx.synth_mcx_noaux_v24, mcx.synth_mcx_noaux_hp24):
        assert noaux(num_ctrl).num_qubits == num_ctrl + 1


@pytest.mark.parametrize("num_ctrl", [10, 12])
def test_large_instance_dirty_i15_cx_bound(num_ctrl):
    # the documented upper bound for the default decomposition
    cx = mcx.synth_mcx_n_dirty_i15(num_ctrl).count_ops().get("cx", 0)
    assert cx <= 8 * num_ctrl - 6


@pytest.mark.parametrize("num_ctrl", [10, 12])
def test_large_instance_kg24_toffoli_counts(num_ctrl):
    assert _toffoli_count(mcx.synth_mcx_1_clean_kg24(num_ctrl)) == 2 * num_ctrl - 3
    assert _toffoli_count(mcx.synth_mcx_2_clean_kg24(num_ctrl)) == 2 * num_ctrl - 3
    assert _toffoli_count(mcx.synth_mcx_1_dirty_kg24(num_ctrl)) == 4 * num_ctrl - 8
    assert _toffoli_count(mcx.synth_mcx_2_dirty_kg24(num_ctrl)) == 4 * num_ctrl - 8


@pytest.mark.parametrize("fn", ALL_PUBLIC_SYNTHESIS, ids=lambda f: f.__name__)
def test_results_are_parameter_free(fn):
    circ = fn(4)
    assert circ.parameters == set()
    assert isinstance(circ, QuantumCircuit)
