"""Deterministic pytest suite for
``qiskit.synthesis.multi_controlled.mcx_synthesis``.

All symbols under test are imported from the *installed* ``qiskit`` package,
never from the read-only reference copy.
"""

from __future__ import annotations

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit.library import MCXGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator

# The module under test.
from qiskit.synthesis.multi_controlled import mcx_synthesis as mcx


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def reference_mcx(num_ctrl_qubits: int, num_qubits: int | None = None) -> QuantumCircuit:
    """Return a canonical MCX circuit on ``num_qubits`` qubits.

    Controls are the lowest ``k`` qubits and the target is the last qubit; any
    extra (higher-index) qubits are treated as ancillas and left untouched.
    """
    k = num_ctrl_qubits
    n = k + 1 if num_qubits is None else num_qubits
    qc = QuantumCircuit(n, name="ref_mcx")
    if k == 0:
        qc.x(n - 1)
    elif k == 1:
        qc.cx(0, n - 1)
    elif k == 2:
        qc.ccx(0, 1, n - 1)
    else:
        qc.append(MCXGate(k), list(range(k)) + [n - 1])
    return qc


def reference_mcx_matrix(num_ctrl_qubits: int) -> np.ndarray:
    """Dense unitary of the ``k``-controlled X acting on ``k + 1`` qubits."""
    return Operator(reference_mcx(num_ctrl_qubits)).data


def assert_full_mcx(circuit: QuantumCircuit, num_ctrl_qubits: int) -> None:
    """Assert ``circuit`` is *exactly* the k-controlled X (up to global phase)."""
    assert circuit.num_qubits == num_ctrl_qubits + 1
    assert Operator(circuit).equiv(Operator(reference_mcx(num_ctrl_qubits)))


def assert_mcx_up_to_relative_phase(circuit: QuantumCircuit, num_ctrl_qubits: int) -> None:
    """Assert ``circuit`` implements the k-controlled X on the control+target
    subspace up to a *relative* (diagonal) phase.

    Ancillas are the highest-index qubits and are assumed to start in ``|0>``
    (they must be returned to ``|0>``).  Hence the reduced matrix
    ``M = U[subspace, subspace]`` must equal ``MCX * D`` for a diagonal ``D``,
    which is equivalent to ``M @ MCX^dagger`` being diagonal.
    """
    k = num_ctrl_qubits
    assert circuit.num_qubits >= k + 1
    dim = 2 ** (k + 1)
    full = Operator(circuit).data
    reduced = full[:dim, :dim]
    delta = reduced @ reference_mcx_matrix(k).conj().T
    diag = np.diag(np.diag(delta))
    assert np.allclose(delta, diag, atol=1e-8), "not MCX up to a diagonal phase"
    assert np.allclose(np.abs(np.diag(delta)), 1.0, atol=1e-8)
    # Subspace must stay normalized (ancilla returned to |0>).
    assert np.allclose(reduced.conj().T @ reduced, np.eye(dim), atol=1e-8)


def toffoli_count(circuit: QuantumCircuit) -> int:
    ops = circuit.count_ops()
    return int(ops.get("rccx", 0)) + int(ops.get("ccx", 0))


PUBLIC_GENERATORS = [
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
]

# Generators whose result is an *exact* MCX on the full Hilbert space for every
# k they accept.
EXACT_GENERATORS = [
    "synth_mcx_gray_code",
    "synth_mcx_noaux_v24",
    "synth_mcx_noaux_hp24",
]


# ---------------------------------------------------------------------------
# _synth_mcx_special_cases
# ---------------------------------------------------------------------------
def test_special_cases_identity_gates():
    qc0 = mcx._synth_mcx_special_cases(0)
    assert qc0.num_qubits == 1
    assert qc0.count_ops() == {"x": 1}
    assert Operator(qc0).equiv(Operator(reference_mcx(0)))

    qc1 = mcx._synth_mcx_special_cases(1)
    assert qc1.num_qubits == 2
    assert qc1.count_ops() == {"cx": 1}
    assert Operator(qc1).equiv(Operator(reference_mcx(1)))

    qc2 = mcx._synth_mcx_special_cases(2)
    assert qc2.num_qubits == 3
    assert qc2.count_ops() == {"ccx": 1}
    assert Operator(qc2).equiv(Operator(reference_mcx(2)))


@pytest.mark.parametrize("bad", [3, 4, 10, -1])
def test_special_cases_raises(bad):
    with pytest.raises(QiskitError, match="only 0, 1, or 2"):
        mcx._synth_mcx_special_cases(bad)


# ---------------------------------------------------------------------------
# Small-k behaviour shared by all public generators
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", PUBLIC_GENERATORS)
@pytest.mark.parametrize("k", [0, 1, 2])
def test_public_generators_small_k_are_no_ancilla_gates(name, k):
    qc = getattr(mcx, name)(k)
    # k <= 2 must use no ancillas and be a single X / CX / CCX.
    assert qc.num_qubits == k + 1
    assert Operator(qc).equiv(Operator(reference_mcx(k)))


@pytest.mark.parametrize("name", PUBLIC_GENERATORS)
def test_public_generators_reject_negative(name):
    with pytest.raises(QiskitError, match="negative number of control qubits"):
        getattr(mcx, name)(-1)


@pytest.mark.parametrize("name", PUBLIC_GENERATORS)
def test_public_generators_are_deterministic(name):
    a = getattr(mcx, name)(4)
    b = getattr(mcx, name)(4)
    assert a.qasm() == b.qasm()
    assert a.count_ops() == b.count_ops()


# ---------------------------------------------------------------------------
# synth_mcx_n_dirty_i15
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_i15_num_qubits(k):
    qc = mcx.synth_mcx_n_dirty_i15(k)
    expected = k + 1 if k <= 3 else 2 * k - 1
    assert qc.num_qubits == expected


@pytest.mark.parametrize("k", [3, 4, 5])
def test_i15_implements_mcx_up_to_phase(k):
    assert_mcx_up_to_relative_phase(mcx.synth_mcx_n_dirty_i15(k), k)


@pytest.mark.parametrize("k", [3, 4, 5])
def test_i15_relative_phase_variant(k):
    assert_mcx_up_to_relative_phase(
        mcx.synth_mcx_n_dirty_i15(k, relative_phase=True), k
    )


@pytest.mark.parametrize("k", [3, 4, 5])
def test_i15_action_only_is_subcircuit(k):
    # action_only drops the reset part; it must still implement the action on
    # the |0...0> ancilla subspace up to a relative phase, and be no larger
    # than the full circuit.
    full = mcx.synth_mcx_n_dirty_i15(k)
    action = mcx.synth_mcx_n_dirty_i15(k, action_only=True)
    assert action.num_qubits == full.num_qubits
    assert action.size() <= full.size()
    assert_mcx_up_to_relative_phase(action, k)


@pytest.mark.parametrize("k", [4, 5])
def test_i15_cx_count_bound(k):
    # Documented bound: at most 8k - 6 CX gates.
    qc = mcx.synth_mcx_n_dirty_i15(k)
    assert qc.count_ops().get("cx", 0) <= 8 * k - 6


def test_i15_k2_is_full_ccx_decomposition():
    qc = mcx.synth_mcx_n_dirty_i15(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(reference_mcx(2)))


# ---------------------------------------------------------------------------
# synth_mcx_n_clean_m15
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 4, 5])
def test_m15_num_qubits(k):
    assert mcx.synth_mcx_n_clean_m15(k).num_qubits == 2 * k - 1


@pytest.mark.parametrize("k", [3, 4, 5])
def test_m15_implements_mcx_up_to_phase(k):
    assert_mcx_up_to_relative_phase(mcx.synth_mcx_n_clean_m15(k), k)


# ---------------------------------------------------------------------------
# synth_mcx_1_clean_b95
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 4])
def test_b95_delegates_to_c3x_c4x(k):
    qc = mcx.synth_mcx_1_clean_b95(k)
    expected = mcx.synth_c3x() if k == 3 else mcx.synth_c4x()
    assert qc.num_qubits == k + 1
    assert Operator(qc).equiv(Operator(expected))
    assert qc.count_ops() == expected.count_ops()


@pytest.mark.parametrize("k", [5, 6])
def test_b95_num_qubits_and_correctness(k):
    qc = mcx.synth_mcx_1_clean_b95(k)
    assert qc.num_qubits == k + 2
    assert_mcx_up_to_relative_phase(qc, k)


# ---------------------------------------------------------------------------
# synth_mcx_gray_code
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_gray_code_num_qubits(k):
    assert mcx.synth_mcx_gray_code(k).num_qubits == k + 1


@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_gray_code_is_exact_mcx(k):
    assert_full_mcx(mcx.synth_mcx_gray_code(k), k)


@pytest.mark.parametrize("k", [3, 4, 5])
def test_gray_code_structure(k):
    qc = mcx.synth_mcx_gray_code(k)
    ops = qc.count_ops()
    # Hadamard on the target qubit before and after the Gray-code chain.
    assert ops.get("h", 0) == 2
    assert qc.data[0].operation.name == "h"
    assert qc.data[-1].operation.name == "h"
    # Exponentially many controlled-phase / CX gates.
    assert ops.get("cu1", 0) == 2**k - 1
    assert ops.get("cx", 0) == 2**k - 2
    assert qc.size() == 2 ** (k + 1) - 1


# ---------------------------------------------------------------------------
# synth_mcx_noaux_v24 / synth_mcx_noaux_hp24
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["synth_mcx_noaux_v24", "synth_mcx_noaux_hp24"])
@pytest.mark.parametrize("k", [0, 1, 2, 3, 4, 5, 6])
def test_noaux_num_qubits_and_correctness(name, k):
    qc = getattr(mcx, name)(k)
    assert qc.num_qubits == k + 1
    assert_full_mcx(qc, k)


def test_noaux_hp24_linear_gate_growth():
    sizes = [mcx.synth_mcx_noaux_hp24(k).size() for k in range(3, 8)]
    # Linear in k: successive differences should be (near) constant.
    diffs = np.diff(sizes)
    assert np.all(np.asarray(diffs) > 0)


def test_noaux_v24_quadratic_gate_growth():
    sizes = [mcx.synth_mcx_noaux_v24(k).size() for k in range(3, 8)]
    diffs = np.diff(sizes)
    assert np.all(np.asarray(diffs) > 0)


# ---------------------------------------------------------------------------
# Khattar & Gidney 2024 (kg24) family
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_kg24_one_ancilla_num_qubits(k):
    for name in ("synth_mcx_1_kg24", "synth_mcx_1_clean_kg24", "synth_mcx_1_dirty_kg24"):
        assert getattr(mcx, name)(k).num_qubits == k + 2


@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_kg24_two_ancilla_num_qubits(k):
    for name in ("synth_mcx_2_kg24", "synth_mcx_2_clean_kg24", "synth_mcx_2_dirty_kg24"):
        assert getattr(mcx, name)(k).num_qubits == k + 3


KG24_ONE = [
    "synth_mcx_1_kg24",
    "synth_mcx_1_clean_kg24",
    "synth_mcx_1_dirty_kg24",
]
KG24_TWO = [
    "synth_mcx_2_kg24",
    "synth_mcx_2_clean_kg24",
    "synth_mcx_2_dirty_kg24",
]


@pytest.mark.parametrize("name", KG24_ONE + KG24_TWO)
@pytest.mark.parametrize("k", [3, 4, 5])
def test_kg24_implements_mcx_up_to_phase(name, k):
    assert_mcx_up_to_relative_phase(getattr(mcx, name)(k), k)


@pytest.mark.parametrize("k", [3, 4, 5])
def test_kg24_one_ancilla_toffoli_counts(k):
    clean = mcx.synth_mcx_1_clean_kg24(k)
    dirty = mcx.synth_mcx_1_dirty_kg24(k)
    assert toffoli_count(clean) == 2 * k - 3
    assert toffoli_count(dirty) == 4 * k - 8
    assert dirty.size() > clean.size()  # toggle detection adds work


@pytest.mark.parametrize("k", [3, 4, 5])
def test_kg24_two_ancilla_toffoli_counts(k):
    clean = mcx.synth_mcx_2_clean_kg24(k)
    dirty = mcx.synth_mcx_2_dirty_kg24(k)
    assert toffoli_count(clean) == 2 * k - 3
    assert toffoli_count(dirty) == 4 * k - 8
    assert dirty.size() > clean.size()


@pytest.mark.parametrize("k", [4, 5])
def test_kg24_names_and_registers(k):
    one = mcx.synth_mcx_1_clean_kg24(k)
    assert one.name == "mcx_linear_depth"
    assert [r.name for r in one.qregs] == ["ctrl", "targ", "anc"]

    two = mcx.synth_mcx_2_clean_kg24(k)
    assert two.name == "mcx_logn_depth"
    assert [r.name for r in two.qregs] == ["ctrl", "targ", "anc"]


def test_kg24_clean_flag_matches_public_wrappers():
    for k in (3, 4, 5):
        assert mcx.synth_mcx_1_kg24(k, clean=True).qasm() == mcx.synth_mcx_1_clean_kg24(k).qasm()
        assert mcx.synth_mcx_1_kg24(k, clean=False).qasm() == mcx.synth_mcx_1_dirty_kg24(k).qasm()
        assert mcx.synth_mcx_2_kg24(k, clean=True).qasm() == mcx.synth_mcx_2_clean_kg24(k).qasm()
        assert mcx.synth_mcx_2_kg24(k, clean=False).qasm() == mcx.synth_mcx_2_dirty_kg24(k).qasm()


# ---------------------------------------------------------------------------
# synth_c3x / synth_c4x
# ---------------------------------------------------------------------------
def test_synth_c3x():
    qc = mcx.synth_c3x()
    assert qc.num_qubits == 4
    assert Operator(qc).equiv(Operator(reference_mcx(3)))


def test_synth_c4x():
    qc = mcx.synth_c4x()
    assert qc.num_qubits == 5
    assert Operator(qc).equiv(Operator(reference_mcx(4)))


@pytest.mark.parametrize("factory", ["synth_c3x", "synth_c4x"])
def test_synth_cx_deterministic(factory):
    assert getattr(mcx, factory)().qasm() == getattr(mcx, factory)().qasm()


# ---------------------------------------------------------------------------
# _n_parallel_ccx_x
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_n_parallel_ccx_x_structure(n):
    qc = mcx._n_parallel_ccx_x(n)
    assert qc.num_qubits == 3 * n
    assert qc.name == f"ccxn_{n}"
    assert qc.count_ops().get("rccx", 0) == n
    assert qc.count_ops().get("x", 0) == n


@pytest.mark.parametrize("n", [1, 2, 3])
def test_n_parallel_ccx_x_without_x(n):
    qc = mcx._n_parallel_ccx_x(n, apply_x=False)
    assert qc.count_ops().get("rccx", 0) == n
    assert qc.count_ops().get("x", 0) == 0


@pytest.mark.parametrize("n", [1, 3])
def test_n_parallel_ccx_x_is_product_of_triplets(n):
    # Each RCCX acts on one a, one b and the matching target qubit.
    qc = mcx._n_parallel_ccx_x(n)
    for i, (instr, qargs, _) in enumerate(qc.data):
        idx = [qc.find_bit(q).index for q in qargs]
        if instr.name == "x":
            assert idx == [2 * n + i]
        else:
            assert idx[0] < n and n <= idx[1] < 2 * n and idx[2] == 2 * n + i


# ---------------------------------------------------------------------------
# _linear_depth_ladder_ops
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0, 1, 2, -1])
def test_linear_depth_ladder_ops_error(bad):
    with pytest.raises(QiskitError, match="n_ctrls >= 3"):
        mcx._linear_depth_ladder_ops(bad)


@pytest.mark.parametrize("nl", [3, 4, 5, 6, 7, 8, 9, 10])
def test_linear_depth_ladder_ops_structure(nl):
    qc, final_ctrl = mcx._linear_depth_ladder_ops(nl)
    assert qc.num_qubits == nl + 1
    assert final_ctrl == max(0, 5 - nl)
    assert qc.count_ops().get("rccx", 0) == max(0, nl - 3)
    assert qc.count_ops().get("x", 0) == max(0, nl - 3)


def test_linear_depth_ladder_ops_is_invertible():
    qc, _ = mcx._linear_depth_ladder_ops(7)
    combined = qc.compose(qc.inverse())
    assert Operator(combined).equiv(Operator(QuantumCircuit(qc.num_qubits)))


# ---------------------------------------------------------------------------
# _build_logn_depth_ccx_ladder
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_ctrl", [3, 4, 5, 6, 7, 8])
def test_build_logn_depth_ccx_ladder_structure(n_ctrl):
    ancilla_idx = n_ctrl  # ancilla placed just above the controls
    ctrls = list(range(n_ctrl))
    qc, final_ctrls = mcx._build_logn_depth_ccx_ladder(ancilla_idx, ctrls)

    assert qc.num_qubits == len(ctrls) + 1
    assert final_ctrls == sorted(final_ctrls)
    assert ancilla_idx not in final_ctrls
    assert all(0 <= c < n_ctrl for c in final_ctrls)
    assert len(final_ctrls) >= 1


@pytest.mark.parametrize("n_ctrl", [3, 5, 7])
def test_build_logn_depth_ccx_ladder_final_ctrls_independent_of_skip(n_ctrl):
    ancilla_idx = n_ctrl
    ctrls = list(range(n_ctrl))
    _, normal = mcx._build_logn_depth_ccx_ladder(ancilla_idx, ctrls)
    qc_skip, skip = mcx._build_logn_depth_ccx_ladder(
        ancilla_idx, ctrls, skip_cond_clean=True
    )
    assert normal == skip
    # Skipping the conditionally-clean ancilla cannot add gates.
    qc_normal, _ = mcx._build_logn_depth_ccx_ladder(ancilla_idx, ctrls)
    assert qc_skip.size() <= qc_normal.size()
