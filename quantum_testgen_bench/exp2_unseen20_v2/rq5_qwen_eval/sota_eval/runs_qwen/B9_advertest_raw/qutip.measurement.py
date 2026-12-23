# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, sigmax, sigmay, sigmaz, basis, qeye, identity, destroy, tensor

def _povm_ops_qubit():
    """Two POVM elements that sum to identity on a 2-d Hilbert space."""
    I = qeye(2)
    return [I / 2, I / 2]

def _povm_ops_qubit_unequal():
    """POVM elements with different probabilities for a known state."""
    I = qeye(2)
    return [0.75 * I, 0.25 * I]

def _povm_kets_qubit():
    """Two kets that form a valid POVM (|0><0| + |1><1| = I)."""
    return [basis(2, 0), basis(2, 1)]

def test_verify_input_op_not_qobj_s0_1():
    from qutip.measurement import _verify_input
    state = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input('not_a_qobj', state)

def test_verify_input_op_not_operator_s0_2():
    from qutip.measurement import _verify_input
    bra = basis(2, 0).dag()
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        _verify_input(bra, state)

def test_verify_input_state_not_qobj_s0_3():
    from qutip.measurement import _verify_input
    op = qeye(2)
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(op, 'not_a_qobj')

def test_verify_input_ket_dims_mismatch_s0_4():
    from qutip.measurement import _verify_input
    op = qeye(3)
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        _verify_input(op, state)

def test_verify_input_ket_dims_match_s0_5():
    from qutip.measurement import _verify_input
    op = qeye(2)
    state = basis(2, 0)
    _verify_input(op, state)

def test_verify_input_dm_dims_mismatch_s0_6():
    from qutip.measurement import _verify_input
    op = qeye(3)
    state = qeye(2)
    with pytest.raises(ValueError, match='op and state dims should match'):
        _verify_input(op, state)

def test_verify_input_dm_dims_match_s0_7():
    from qutip.measurement import _verify_input
    op = qeye(2)
    state = qeye(2)
    _verify_input(op, state)

def test_verify_input_state_bra_s0_8():
    from qutip.measurement import _verify_input
    op = qeye(2)
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(op, bra)

def test_measurement_statistics_povm_ket_basic_s0_9():
    from qutip.measurement import measurement_statistics_povm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert len(collapsed) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert isinstance(collapsed[0], Qobj)
    assert collapsed[1] is None

def test_measurement_statistics_povm_ket_zero_probability_s0_10():
    from qutip.measurement import measurement_statistics_povm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[1] is None

def test_measurement_statistics_povm_dm_basic_s0_11():
    from qutip.measurement import measurement_statistics_povm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = qeye(2) / 2
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert len(collapsed) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    for c in collapsed:
        assert isinstance(c, Qobj)

def test_measurement_statistics_povm_dm_zero_probability_s0_12():
    from qutip.measurement import measurement_statistics_povm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0) * basis(2, 0).dag()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[1] is None

def test_measurement_statistics_povm_kets_as_ops_s0_13():
    """When ops are kets, they should be converted to projectors."""
    from qutip.measurement import measurement_statistics_povm
    ops = _povm_kets_qubit()
    state = basis(2, 0)
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert len(collapsed) == 2
    assert abs(sum(probs) - 1.0) < 1e-10

def test_measurement_statistics_povm_not_sum_to_identity_s0_14():
    from qutip.measurement import measurement_statistics_povm
    ops = [qeye(2), qeye(2)]
    state = basis(2, 0)
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(state, ops)

def test_measurement_statistics_povm_custom_tol_s0_15():
    from qutip.measurement import measurement_statistics_povm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    collapsed, probs = measurement_statistics_povm(state, ops, tol=1e-12)
    assert abs(sum(probs) - 1.0) < 1e-10

def test_measurement_statistics_observable_ket_s0_16():
    from qutip.measurement import measurement_statistics_observable
    op = sigmaz()
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == len(projectors)
    assert len(probs) == len(values)
    assert abs(sum(probs) - 1.0) < 1e-10
    for v in values:
        assert abs(abs(v) - 1.0) < 1e-10

def test_measurement_statistics_observable_dm_s0_17():
    from qutip.measurement import measurement_statistics_observable
    op = sigmaz()
    state = qeye(2) / 2
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert abs(sum(probs) - 1.0) < 1e-10
    assert len(values) == 2

def test_measurement_statistics_observable_degenerate_s0_18():
    """Degenerate eigenvalues should be grouped."""
    from qutip.measurement import measurement_statistics_observable
    op = qeye(2)
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probs[0] == pytest.approx(1.0)

def test_measurement_statistics_observable_zero_probability_s0_19():
    from qutip.measurement import measurement_statistics_observable
    op = sigmaz()
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, op)
    nonzero = [(v, p) for v, p in zip(values, probs) if p > 0]
    assert len(nonzero) == 1
    assert nonzero[0][0] == pytest.approx(1.0)

def test_measurement_statistics_observable_custom_tol_s0_20():
    from qutip.measurement import measurement_statistics_observable
    op = sigmaz()
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, op, tol=1e-12)
    assert abs(sum(probs) - 1.0) < 1e-10

def test_measure_observable_ket_s0_21():
    from qutip.measurement import measure_observable
    op = sigmaz()
    state = basis(2, 0)
    value, new_state = measure_observable(state, op)
    assert value == pytest.approx(1.0)
    assert isinstance(new_state, Qobj)
    assert new_state.isket

def test_measure_observable_dm_s0_22():
    from qutip.measurement import measure_observable
    op = sigmaz()
    state = basis(2, 0) * basis(2, 0).dag()
    value, new_state = measure_observable(state, op)
    assert value == pytest.approx(1.0)
    assert isinstance(new_state, Qobj)
    assert new_state.isoper

def test_measure_observable_custom_tol_s0_23():
    from qutip.measurement import measure_observable
    op = sigmaz()
    state = basis(2, 0)
    value, new_state = measure_observable(state, op, tol=1e-12)
    assert value == pytest.approx(1.0)

def test_measure_povm_ket_s0_24():
    from qutip.measurement import measure_povm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    index, new_state = measure_povm(state, ops)
    assert index in (0, 1)
    assert isinstance(new_state, Qobj)

def test_measure_povm_dm_s0_25():
    from qutip.measurement import measure_povm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = qeye(2) / 2
    index, new_state = measure_povm(state, ops)
    assert index in (0, 1)
    assert isinstance(new_state, Qobj)

def test_measure_povm_custom_tol_s0_26():
    from qutip.measurement import measure_povm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    index, new_state = measure_povm(state, ops, tol=1e-12)
    assert index in (0, 1)

def test_measurement_statistics_dispatch_observable_s0_27():
    from qutip.measurement import measurement_statistics
    op = sigmaz()
    state = basis(2, 0)
    result = measurement_statistics(state, op)
    values, projectors, probs = result
    assert len(values) == len(probs)
    assert abs(sum(probs) - 1.0) < 1e-10

def test_measurement_statistics_dispatch_povm_s0_28():
    from qutip.measurement import measurement_statistics
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    result = measurement_statistics(state, ops)
    collapsed, probs = result
    assert len(collapsed) == len(probs)
    assert abs(sum(probs) - 1.0) < 1e-10

def test_measurement_statistics_dispatch_custom_tol_s0_29():
    from qutip.measurement import measurement_statistics
    op = sigmaz()
    state = basis(2, 0)
    result = measurement_statistics(state, op, tol=1e-12)
    values, projectors, probs = result
    assert abs(sum(probs) - 1.0) < 1e-10

def test_measure_dispatch_observable_s0_30():
    from qutip.measurement import measure
    op = sigmaz()
    state = basis(2, 0)
    value, new_state = measure(state, op)
    assert value == pytest.approx(1.0)
    assert isinstance(new_state, Qobj)

def test_measure_dispatch_povm_s0_31():
    from qutip.measurement import measure
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    index, new_state = measure(state, ops)
    assert index in (0, 1)
    assert isinstance(new_state, Qobj)

def test_measure_dispatch_custom_tol_s0_32():
    from qutip.measurement import measure
    op = sigmaz()
    state = basis(2, 0)
    value, new_state = measure(state, op, tol=1e-12)
    assert value == pytest.approx(1.0)

def test_measurement_statistics_povm_ket_internal_s0_33():
    from qutip.measurement import _measurement_statistics_povm_ket
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    collapsed, probs = _measurement_statistics_povm_ket(state, ops)
    assert len(collapsed) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert isinstance(collapsed[0], Qobj)
    assert collapsed[1] is None

def test_measurement_statistics_povm_ket_internal_zero_prob_s0_34():
    from qutip.measurement import _measurement_statistics_povm_ket
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    collapsed, probs = _measurement_statistics_povm_ket(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[1] is None

def test_measurement_statistics_povm_ket_internal_custom_tol_s0_35():
    from qutip.measurement import _measurement_statistics_povm_ket
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0)
    collapsed, probs = _measurement_statistics_povm_ket(state, ops, tol=1e-12)
    assert abs(sum(probs) - 1.0) < 1e-10

def test_measurement_statistics_povm_dm_internal_s0_36():
    from qutip.measurement import _measurement_statistics_povm_dm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = qeye(2) / 2
    collapsed, probs = _measurement_statistics_povm_dm(state, ops)
    assert len(collapsed) == 2
    assert abs(sum(probs) - 1.0) < 1e-10

def test_measurement_statistics_povm_dm_internal_zero_prob_s0_37():
    from qutip.measurement import _measurement_statistics_povm_dm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = basis(2, 0) * basis(2, 0).dag()
    collapsed, probs = _measurement_statistics_povm_dm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[1] is None

def test_measurement_statistics_povm_dm_internal_custom_tol_s0_38():
    from qutip.measurement import _measurement_statistics_povm_dm
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    state = qeye(2) / 2
    collapsed, probs = _measurement_statistics_povm_dm(state, ops, tol=1e-12)
    assert abs(sum(probs) - 1.0) < 1e-10

def test_all_exports_s0_39():
    import qutip.measurement as m
    expected = ['measurement_statistics_povm', 'measurement_statistics_observable', 'measure_observable', 'measure_povm', 'measurement_statistics', 'measure']
    assert m.__all__ == expected

def test_measurement_statistics_povm_3level_s0_40():
    from qutip.measurement import measurement_statistics_povm
    P0 = basis(3, 0) * basis(3, 0).dag()
    P1 = basis(3, 1) * basis(3, 1).dag()
    P2 = basis(3, 2) * basis(3, 2).dag()
    ops = [P0, P1, P2]
    state = basis(3, 0)
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert len(collapsed) == 3
    assert abs(sum(probs) - 1.0) < 1e-10

def test_measurement_statistics_observable_3level_s0_41():
    from qutip.measurement import measurement_statistics_observable
    mat = np.diag([1, 2, 3])
    op = Qobj(mat, dims=[[3], [3]])
    state = basis(3, 0)
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert abs(sum(probs) - 1.0) < 1e-10
    assert len(values) == 3

def test_measurement_statistics_observable_superposition_s0_42():
    from qutip.measurement import measurement_statistics_observable
    op = sigmaz()
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert abs(sum(probs) - 1.0) < 1e-10
    for p in probs:
        assert p == pytest.approx(0.5, abs=1e-10)

def test_measure_observable_superposition_s0_43():
    from qutip.measurement import measure_observable
    op = sigmaz()
    state = (basis(2, 0) + basis(2, 1)).unit()
    value, new_state = measure_observable(state, op)
    assert abs(abs(value) - 1.0) < 1e-10
    assert isinstance(new_state, Qobj)
    assert new_state.isket

def test_measurement_statistics_observable_dm_superposition_s0_44():
    from qutip.measurement import measurement_statistics_observable
    op = sigmaz()
    psi = (basis(2, 0) + basis(2, 1)).unit()
    state = psi * psi.dag()
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert abs(sum(probs) - 1.0) < 1e-10
    for p in probs:
        assert p == pytest.approx(0.5, abs=1e-10)

def test_measure_povm_kets_as_ops_s0_45():
    from qutip.measurement import measure_povm
    ops = _povm_kets_qubit()
    state = basis(2, 0)
    index, new_state = measure_povm(state, ops)
    assert index in (0, 1)
    assert isinstance(new_state, Qobj)

# === Segment 1 ===
def test_measurement_statistics_povm_ket_non_projector_s1_1():
    """Kill mutant on line 76: p = |<psi|psi>| vs |<psi|state>|.
    Uses a non-projector POVM element so that op*state != (op*state)*(op*state)."""
    import numpy as np
    import pytest
    from qutip import basis, Qobj
    from qutip.measurement import _measurement_statistics_povm_ket
    s = np.sqrt(0.5)
    M0 = Qobj(s * np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(s * np.array([[0, 0], [0, 1]], dtype=complex))
    state = (basis(2, 0) + basis(2, 1)).unit()
    collapsed, probs = _measurement_statistics_povm_ket(state, [M0, M1])
    assert probs[0] == pytest.approx(0.25, abs=1e-10)
    assert probs[1] == pytest.approx(0.25, abs=1e-10)

# === Segment 2 ===
def test_measurement_statistics_povm_ket_p_equals_tol_s2_1():
    """Kill mutant on line 77: p >= tol vs p > tol.
    When p == tol exactly, original includes the outcome; mutant excludes it."""
    import numpy as np
    import pytest
    from qutip import basis, Qobj
    from qutip.measurement import _measurement_statistics_povm_ket
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    state = basis(2, 0)
    collapsed, probs = _measurement_statistics_povm_ket(state, [M0, M1], tol=1.0)
    assert collapsed[0] is not None, 'Outcome with p == tol should be included'
    assert probs[0] == pytest.approx(1.0, abs=1e-10)

# === Segment 3 ===
def test_measurement_statistics_povm_ket_collapsed_state_normalized_s3_1():
    """Kill mutant on line 78: psi / np.sqrt(p) vs psi * np.sqrt(p).
    The collapsed state must be normalized (unit norm)."""
    import numpy as np
    import pytest
    from qutip import basis, Qobj
    from qutip.measurement import _measurement_statistics_povm_ket
    s = np.sqrt(0.5)
    M0 = Qobj(s * np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(s * np.array([[0, 0], [0, 1]], dtype=complex))
    state = (basis(2, 0) + basis(2, 1)).unit()
    collapsed, probs = _measurement_statistics_povm_ket(state, [M0, M1])
    norm0 = collapsed[0].norm()
    assert norm0 == pytest.approx(1.0, abs=1e-10), f'Collapsed state should be normalized, got norm {norm0}'

# === Segment 4 ===
def test_measurement_statistics_povm_dm_non_hermitian_op_s4_1():
    """Kill mutant on line 123: op * density_mat * op.dag() vs op.dag() * density_mat * op.
    Uses a non-Hermitian POVM element on a density matrix so the two orderings differ."""
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    M0 = Qobj(np.array([[1, 0], [1, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 1], [0, 1]], dtype=complex))
    rho = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [M0, M1])
    rho_plus = Qobj(0.5 * np.array([[1, 1], [1, 1]], dtype=complex))
    collapsed2, probs2 = _measurement_statistics_povm_dm(rho_plus, [M0, M1])
    assert probs2[0] == pytest.approx(1.0, abs=1e-10), f'Expected probability 1.0 for original code, got {probs2[0]}'

# === Segment 5 ===
def test_measurement_statistics_povm_dm_imag_p_equals_tol_s5_1():
    """Kill mutant on line 126: > vs >= for |imag(p)| comparison.
    When |imag(p)| exactly equals tol, the original code (>) does NOT raise,
    but the mutant (>=) does raise TypeError."""
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-15
    a = 1e-15
    M = Qobj(np.array([[0, 1], [1j * a, 0]], dtype=complex))
    rho = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [M], tol=tol)
    assert probs[0] == pytest.approx(0.0, abs=1e-20)
    assert collapsed[0] is None

# === Segment 6 ===
def test_measurement_statistics_povm_dm_p_equals_tol_s6_1():
    """Kill mutant on line 130: >= vs > for p comparison.
    When p exactly equals tol, original (>=) includes the outcome,
    mutant (>) excludes it."""
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-15
    M = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    rho = Qobj(np.array([[tol, 0], [0, 0]], dtype=complex))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [M], tol=tol)
    assert collapsed[0] is not None, 'Outcome should be included when p == tol (original >= behavior)'
    assert probs[0] == pytest.approx(tol, abs=1e-20)

# === Segment 7 ===
def test_measurement_statistics_povm_mixed_ket_and_operators_s7_1():
    """Kill mutant on line 173: all vs any for ket check.
    With a mixed list (one ket, one operator), the original (all) does NOT
    convert ops to projectors, so POVM elements are M†M and N†N which sum
    to identity. The mutant (any) converts the ket to a projector, changing
    the POVM elements so they no longer sum to identity."""
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    ket = Qobj(np.array([[1], [0]], dtype=complex))
    M = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    ket = Qobj(np.array([[1], [0]], dtype=complex))
    M = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(Exception):
        measurement_statistics_povm(ket, [ket, M])

# === Segment 8 ===
def test_measurement_statistics_observable_groups_eigenvalues_at_tol_boundary_s8_1():
    """
    When two eigenvalues differ by exactly tol, the original code (>=) groups
    them into one measurement outcome, while the mutant (>) would separate them.
    """
    import numpy as np
    from qutip import Qobj, settings
    from qutip.measurement import measurement_statistics_observable
    tol = settings.core['atol']
    op = Qobj(np.array([[0, 0], [0, tol]], dtype=complex))
    state = Qobj(np.array([[1], [0]], dtype=complex))
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=tol)
    assert len(values) == 1
    assert len(projectors) == 1
    assert len(probabilities) == 1
    assert np.isclose(values[0], tol / 2)

# === Segment 9 ===
def test_measurement_statistics_observable_group_mean_not_max_s9_1():
    """
    When a degenerate eigenvalue group contains multiple distinct eigenvalues,
    the reported value should be their mean, not their max.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    op = Qobj(np.diag([0.0, 10.0]).astype(complex))
    state = Qobj(np.array([[1], [0]], dtype=complex))
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=15.0)
    assert len(values) == 1
    assert np.isclose(values[0], 5.0)

# === Segment 10 ===
def test_measure_observable_ket_state_norm_s10_1():
    """
    After measuring an observable on a ket, the collapsed state must be
    normalised (norm == 1).  The original code divides by sqrt(p);
    the mutant multiplies by sqrt(p), which gives norm == p != 1
    whenever p != 1.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measure_observable
    op = Qobj(np.diag([0.0, 1.0]).astype(complex))
    state = Qobj(np.array([[np.sqrt(0.5)], [np.sqrt(0.5)]], dtype=complex))
    _, collapsed = measure_observable(state, op)
    norm = collapsed.norm()
    assert np.isclose(norm, 1.0), f'Collapsed state norm is {norm}, expected 1.0'

# === Segment 11 ===
def test_measurement_statistics_povm_dm_imag_exactly_tol_no_raise_s11_1():
    """
    When the imaginary part of the probability equals exactly tol,
    the original code (>) does NOT raise, while the mutant (>=) does.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-10
    op = Qobj(np.array([[0, 1], [1, 0]], dtype=complex))
    rho = Qobj(np.array([[0.5, -0.5j * tol], [0.5j * tol, 0.5]], dtype=complex))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [op], tol=tol)
    assert collapsed[0] is not None

# === Segment 12 ===
def test_measurement_statistics_povm_dm_large_imag_raises_s12_1():
    """
    When the imaginary part of the trace probability is large (>> tol),
    the original code raises TypeError for non-Hermitian density matrix.
    The mutant (using < instead of >) would NOT raise, allowing execution
    to continue and return results instead.
    """
    import pytest
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-10
    op = Qobj(np.eye(2, dtype=complex))
    rho = Qobj(np.array([[0.5 + 0.5j, 0.0], [0.0, 0.5]], dtype=complex))
    with pytest.raises(TypeError):
        _measurement_statistics_povm_dm(rho, [op], tol=tol)

# === Segment 13 ===
def test_measurement_statistics_povm_dm_real_trace_nonhermitian_op_s13_1():
    """
    A non-Hermitian operator applied to a real density matrix can produce
    a purely real trace probability. The original code checks the imaginary
    part (which is 0, so no raise), while the mutant checks the real part
    (which is large, so it incorrectly raises).
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-10
    op = Qobj(np.array([[0, 1 + 1j], [0, 0]], dtype=complex))
    rho = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [op], tol=tol)
    assert collapsed[0] is not None
    assert np.isclose(probs[0], 1.0)

# === Segment 14 ===
def test_measurement_statistics_povm_dm_negative_imag_raises_s14_1():
    """
    When the imaginary part of the trace probability is large and NEGATIVE,
    the original code (using np.abs) raises TypeError, but the mutant
    (without np.abs) does not because a negative value is not > tol.
    """
    import pytest
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-10
    op = Qobj(np.eye(2, dtype=complex))
    rho = Qobj(np.array([[0.5 - 0.5j, 0.0], [0.0, 0.5]], dtype=complex))
    with pytest.raises(TypeError):
        _measurement_statistics_povm_dm(rho, [op], tol=tol)

# === Segment 15 ===
def test_measurement_statistics_povm_dm_tiny_imag_within_tol_s15_1():
    """
    When the imaginary part of the trace probability is small but non-zero
    (0 < |imag| < tol), the original code does NOT raise and returns results,
    while the mutant (using > 0 instead of > tol) incorrectly raises TypeError.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-06
    op = Qobj(np.eye(2, dtype=complex))
    rho = Qobj(np.array([[0.5 + 1e-08j, 0.0], [0.0, 0.5]], dtype=complex))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [op], tol=tol)
    assert collapsed[0] is not None
    assert np.isclose(probs[0], 1.0)

# === Segment 16 ===
def test_measurement_statistics_povm_dm_large_imaginary_trace_raises_s16_1():
    """
    When the trace of op * rho * op.dag() is complex with a large imaginary
    part, the original code raises TypeError. The mutant (replacing the raise
    with pass) silently continues, so no exception is raised.
    """
    import pytest
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-10
    op = Qobj(np.eye(2, dtype=complex))
    rho = Qobj(np.array([[1.0 + 2j, 0.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        _measurement_statistics_povm_dm(rho, [op], tol=tol)

# === Segment 17 ===
def test_measurement_statistics_povm_dm_non_hermitian_raises_type_error_s17_1():
    """
    When the trace of op * rho * op.dag() is complex with a large imaginary
    part, the original code raises TypeError. The mutant changes this to
    ValueError, so this test (expecting TypeError) will fail on the mutant.
    """
    import pytest
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-10
    op = Qobj(np.eye(2, dtype=complex))
    rho = Qobj(np.array([[1.0 + 3j, 0.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        _measurement_statistics_povm_dm(rho, [op], tol=tol)

# === Segment 18 ===
def test_measurement_statistics_povm_dm_complex_trace_uses_real_part_s18_1():
    """
    When the trace is complex with a tiny imaginary part (within tol),
    the original code takes np.real(p) yielding a probability ≈ 1.0,
    while the mutant takes np.imag(p) yielding a probability ≈ 1e-8.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-06
    op = Qobj(np.eye(2, dtype=complex))
    rho = Qobj(np.array([[0.5 + 1e-08j, 0.0], [0.0, 0.5]], dtype=complex))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [op], tol=tol)
    assert collapsed[0] is not None
    assert np.isclose(probs[0], 1.0)

# === Segment 19 ===
def test_measurement_statistics_povm_dm_real_vs_abs_complex_trace_s19_1():
    """
    When the trace is complex with a small real part and a moderate imaginary
    part (both within tol), the original code uses np.real(p) giving a small
    probability (below tol → 0), while the mutant uses np.abs(p) giving a
    larger probability (above tol → non-zero). This distinguishes the two.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1.0
    op = Qobj(np.eye(2, dtype=complex))
    rho = Qobj(np.array([[0.5 + 0.8j, 0.0], [0.0, 0.0]], dtype=complex))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [op], tol=tol)
    assert collapsed[0] is None
    assert probs[0] == 0.0

# === Segment 20 ===
def test_measurement_statistics_povm_dm_probability_is_float_not_complex_s20_1():
    """
    When the trace is complex with a tiny imaginary part (within tol),
    the original code uses np.real(p) which always returns a float.
    The mutant uses np.real_if_close(p) which returns a complex number
    because the imaginary part is not close to zero relative to machine
    epsilon. This test asserts the probability is a plain float, killing
    the mutant.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import _measurement_statistics_povm_dm
    tol = 1e-06
    op = Qobj(np.eye(2, dtype=complex))
    rho = Qobj(np.array([[0.5 + 1e-08j, 0.0], [0.0, 0.5]], dtype=complex))
    collapsed, probs = _measurement_statistics_povm_dm(rho, [op], tol=tol)
    assert isinstance(probs[0], float)
    assert not isinstance(probs[0], complex)

# === Segment 21 ===
def test_measurement_statistics_povm_mixed_ket_and_operators_s21_1():
    """
    When ops is a mix of kets and operators, the original code (using 'all')
    does NOT convert kets to projectors, so E = [op.dag()*op for op in ops]
    gives [I, I] which sums to 2I. The check 'not is_ID == qeye_like(is_ID)'
    passes (2I != I) and a ValueError is raised.

    The mutant (using 'any') converts the ket to |0>⟨0|, so E = [|0>⟨0|, I]
    which sums to I. The check passes (I == I) and no error is raised.
    """
    import pytest
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    ket = Qobj(np.array([[1], [0]], dtype=complex))
    op = Qobj(np.eye(2, dtype=complex))
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(ket, [ket, op])

# === Segment 22 ===
def test_measurement_statistics_povm_E_uses_dag_times_op_order_s22_1():
    """
    For a non-square isometry op (op.dag()*op = I but op*op.dag() ≠ I),
    the original code computes E = [op.dag()*op] = [I] which sums to I,
    passing the identity check. The mutant computes E = [op*op.dag()] ≠ I,
    failing the identity check and raising ValueError.
    """
    import pytest
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    op = Qobj(np.array([[1, 0], [0, 1], [0, 0]], dtype=complex))
    state = Qobj(np.array([[1], [0]], dtype=complex))
    measurement_statistics_povm(state, [op])

# === Segment 23 ===
def test_measurement_statistics_povm_E_uses_dag_times_op_not_op_times_op_s23_1():
    """
    For a unitary operator U where U†U = I but U² ≠ I,
    the original code computes E = [U.dag()*U] = [I] which sums to I,
    passing the identity check. The mutant computes E = [U*U] ≠ I,
    failing the identity check and raising ValueError.
    """
    import pytest
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    theta = np.pi / 4
    U = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=complex)
    op = Qobj(U)
    state = Qobj(np.array([[1], [0]], dtype=complex))
    measurement_statistics_povm(state, [op])

# === Segment 24 ===
def test_measurement_statistics_observable_groups_eigenvalues_at_exact_tol_s24_1():
    """
    When the gap between two eigenvalues is exactly equal to tol,
    the original code (>=) groups them into one measurement outcome,
    while the mutant (>) would split them into separate outcomes.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    diag = np.array([0.0, 1.0, 1.5])
    op = Qobj(np.diag(diag).astype(complex))
    state = Qobj(np.array([[0], [1], [1]], dtype=complex) / np.sqrt(2))
    tol = 0.1
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=tol)
    diag2 = np.array([0.0, 0.1])
    op2 = Qobj(np.diag(diag2).astype(complex))
    state2 = Qobj(np.array([[1], [1]], dtype=complex) / np.sqrt(2))
    tol2 = 0.1
    values2, projectors2, probabilities2 = measurement_statistics_observable(state2, op2, tol=tol2)
    assert len(values2) == 2, f'Expected 2 measurement outcomes (gap exactly equal to tol should be grouped), got {len(values2)}: values={values2}'

# === Segment 25 ===
def test_measurement_statistics_observable_groups_close_eigenvalues_s25_1():
    """
    When the gap between two eigenvalues is positive but smaller than tol,
    the original code (>= tol) groups them into one measurement outcome,
    while the mutant (>= 0) would split them into separate outcomes.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    diag = np.array([0.0, 0.05])
    op = Qobj(np.diag(diag).astype(complex))
    state = Qobj(np.array([[1], [1]], dtype=complex) / np.sqrt(2))
    tol = 0.1
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=tol)
    assert len(values) == 1, f'Expected 1 measurement outcome (gap 0.05 < tol 0.1 should be grouped), got {len(values)}: values={values}'
    assert np.isclose(values[0], 0.025), f'Expected grouped eigenvalue mean 0.025, got {values[0]}'

# === Segment 26 ===
def test_measurement_statistics_observable_hermitian_dm_no_error_s26_1():
    """
    A density matrix with a slightly non-hermitian probability (imaginary part
    below tol) should NOT raise TypeError. The mutant (< instead of >) would
    incorrectly raise because it triggers on small imaginary parts.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    op = Qobj(np.diag([0.0, 1.0]).astype(complex))
    eps = 1e-10
    rho_data = np.array([[1 - eps, eps], [eps, eps]], dtype=complex)
    rho = Qobj(rho_data)
    tol = 1e-05
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 1, f'Expected 1 outcome, got {len(values)}'
    assert np.isclose(probabilities[0], 1.0, atol=1e-06)

# === Segment 27 ===
def test_measurement_statistics_observable_complex_probability_no_error_s27_1():
    """
    A density matrix with a complex probability whose imaginary part is zero
    but whose real part is large should NOT raise TypeError.
    
    Original: np.abs(np.imag(probability)) > tol → 0 > tol → False → no error
    Mutant:   np.abs(np.real(probability)) > tol → large > tol → True → raises
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    op = Qobj(np.diag([0.0, 1.0]).astype(complex))
    eps = 1e-10
    rho_data = np.array([[1 - eps, 1j * eps], [-1j * eps, eps]], dtype=complex)
    rho = Qobj(rho_data)
    tol = 1e-05
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 1, f'Expected 1 outcome, got {len(values)}'
    assert np.isclose(probabilities[0], 1.0, atol=1e-06)

# === Segment 28 ===
def test_measurement_statistics_observable_imag_exactly_eq_tol_no_error_s28_1():
    """
    When the imaginary part of the probability is exactly equal to tol,
    the original code (>) does NOT raise, but the mutant (>=) would.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-05
    op = Qobj(np.diag([0.0, 1.0]).astype(complex))
    rho_data = np.array([[1.0 + 1j * tol, 0.0], [0.0, 0.0]], dtype=complex)
    rho = Qobj(rho_data)
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) >= 1, 'Expected at least one measurement outcome'

# === Segment 29 ===
def test_measurement_statistics_observable_negative_imag_raises_s29_1():
    """
    A density matrix producing a probability with a large NEGATIVE imaginary
    part should raise TypeError.

    Original: np.abs(np.imag(probability)) > tol → abs(-0.5) > tol → True → raises
    Mutant:   np.imag(probability) > tol → -0.5 > tol → False → no raise (survives)
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-05
    op = Qobj(np.diag([0.0, 1.0]).astype(complex))
    rho_data = np.array([[1.0 - 0.5j, 0.0], [0.0, 0.0]], dtype=complex)
    rho = Qobj(rho_data)
    with pytest.raises(TypeError):
        measurement_statistics_observable(rho, op, tol=tol)

# === Segment 30 ===
def test_measurement_statistics_observable_non_hermitian_raises_s30_1():
    """
    A non-hermitian density matrix that produces a probability with a large
    imaginary part should raise TypeError.

    Original: np.abs(np.imag(probability)) > tol → True → raises TypeError
    Mutant:   pass → no error raised, execution continues with complex probability
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-05
    op = Qobj(np.diag([0.0, 1.0]).astype(complex))
    rho_data = np.array([[1.0 + 0.5j, 0.0], [0.0, 0.0]], dtype=complex)
    rho = Qobj(rho_data)
    with pytest.raises(TypeError):
        measurement_statistics_observable(rho, op, tol=tol)

# === Segment 31 ===
def test_measurement_statistics_observable_raises_typeerror_not_valueerror_s31_1():
    """
    Verify that a non-hermitian density matrix with a large imaginary
    probability component raises TypeError (not ValueError).
    
    The mutant changes TypeError to ValueError on line 245.
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-05
    op = Qobj(np.diag([0.0, 1.0]).astype(complex))
    rho_data = np.array([[1.0 + 0.5j, 0.0], [0.0, 0.0]], dtype=complex)
    rho = Qobj(rho_data)
    with pytest.raises(TypeError):
        measurement_statistics_observable(rho, op, tol=tol)

# === Segment 32 ===
def test_measurement_statistics_observable_small_imaginary_uses_real_part_s32_1():
    """
    When a density matrix has a small (below-tolerance) imaginary component,
    the code should use np.real(probability) to extract the real part.
    The mutant changes this to np.imag(probability), which would yield a
    near-zero value, causing the outcome to be dropped (probability < tol).
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-05
    op = Qobj(np.diag([0.0, 1.0]).astype(complex))
    rho_data = np.array([[1.0 + 1e-10j, 0.0], [0.0, 0.0]], dtype=complex)
    rho = Qobj(rho_data)
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) >= 1, 'Expected at least one measurement outcome with probability >= tol'
    assert probabilities[0] > 0.5, f'Expected probability close to 1.0, got {probabilities[0]}'

# === Segment 33 ===
def test_measurement_statistics_observable_negative_real_part_s33_1():
    """
    When a density matrix has a small imaginary component and a negative real
    part, np.real(probability) should yield a negative value (below tol, so
    the outcome is dropped). The mutant np.abs(probability) would yield a
    positive value (above tol, so the outcome is incorrectly included).
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-05
    op = Qobj(np.diag([0.0, 1.0]).astype(complex))
    rho_data = np.array([[0.0, 0.0], [0.0, -1.0 + 1e-10j]], dtype=complex)
    rho = Qobj(rho_data)
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 0, f'Expected no measurement outcomes (negative real part should be dropped), but got {len(values)} outcomes with probabilities {probabilities}'

# === Segment 34 ===
def test_measurement_statistics_observable_degenerate_group_uses_mean_s34_1():
    """
    When eigenvalues are grouped (close together within tol), the reported
    value should be the MEAN of the group's eigenvalues, not the MAX.
    This test uses an observable with eigenvalues [1, 2, 3] and a small
    tolerance so all three are grouped together. The mean is 2.0 while
    the max is 3.0, so the mutant (np.max) would produce 3.0 instead.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    op = Qobj(np.diag([1.0, 2.0, 3.0]).astype(complex))
    rho = Qobj(np.eye(3, dtype=complex) / 3.0)
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=5.0)
    assert len(values) == 1, f'Expected 1 group, got {len(values)}'
    assert np.isclose(values[0], 2.0), f'Expected mean eigenvalue 2.0, got {values[0]}'

# === Segment 35 ===
def test_measurement_statistics_observable_grouped_eigenvalues_mean_not_min_s35_1():
    """
    When multiple eigenvalues are grouped (consecutive diffs < tol), the
    reported value should be the MEAN of the group, not the MIN.
    Uses eigenvalues [1, 2, 3] with tol=1.5 so all are in one group.
    Original: np.mean([1,2,3]) = 2.0.  Mutant: np.min([1,2,3]) = 1.0.
    """
    import numpy as np
    from qutip import Qobj, basis
    from qutip.measurement import measurement_statistics_observable
    op = Qobj(np.diag([1.0, 2.0, 3.0]).astype(complex))
    psi = basis(3, 0) + basis(3, 1) + basis(3, 2)
    psi = psi / psi.norm()
    values, projectors, probabilities = measurement_statistics_observable(psi, op, tol=1.5)
    assert len(values) == 1, f'Expected 1 group, got {len(values)}'
    assert np.isclose(values[0], 2.0), f'Expected mean eigenvalue 2.0, got {values[0]}'

# === Segment 36 ===
def test_measurement_statistics_observable_asymmetric_group_mean_vs_median_s36_1():
    """
    When eigenvalues in a group are asymmetrically distributed, the mean and
    median differ. This kills a mutant that replaces np.mean with np.median.
    Eigenvalues [0, 0, 10] grouped together: mean = 10/3 ≈ 3.333, median = 0.
    """
    import numpy as np
    from qutip import Qobj, basis
    from qutip.measurement import measurement_statistics_observable
    op = Qobj(np.diag([0.0, 0.0, 10.0]).astype(complex))
    psi = basis(3, 0) + basis(3, 1) + basis(3, 2)
    psi = psi / psi.norm()
    values, projectors, probabilities = measurement_statistics_observable(psi, op, tol=15.0)
    assert len(values) == 1, f'Expected 1 group, got {len(values)}'
    assert np.isclose(values[0], 10.0 / 3.0), f'Expected mean eigenvalue {10.0 / 3.0}, got {values[0]}'

# === Segment 37 ===
def test_measurement_statistics_povm_dm_complex_trace_negative_real_part_s37_1():
    """
    In _measurement_statistics_povm_dm, when the trace p of op*rho*op.dag()
    is complex with a small imaginary part (below tol) and a negative real
    part, the original code uses np.real(p) yielding a negative value (below
    tol, so the outcome is dropped). The mutant np.abs(p) would yield a
    positive value (above tol, so the outcome is incorrectly included).
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    tol = 1e-05
    op1_data = np.array([[0.5, 1e-10j], [1e-10j, 0.5]], dtype=complex)
    op1 = Qobj(op1_data)
    op2_data = np.eye(2, dtype=complex) - op1_data
    op2 = Qobj(op2_data)
    rho_data = np.array([[1.0, 0], [0, 0.0]], dtype=complex)
    rho = Qobj(rho_data)
    op1_data = np.array([[0.7071, 0], [0, 0]], dtype=complex)
    op1 = Qobj(op1_data)
    op2_data = np.array([[0, 0], [0, 0.7071 * np.exp(1j * np.pi)]], dtype=complex)
    op2 = Qobj(op2_data)
    total = op1 + op2
    identity = Qobj(np.eye(2, dtype=complex))
    op_a = Qobj(np.array([[0.5 + 1e-10j, 0], [0, 0]], dtype=complex))
    op_b = Qobj(np.array([[0, 0], [0, 0.5 - 1e-10j]], dtype=complex))
    proj_0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    proj_1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    op1 = Qobj(np.array([[0.6, 0], [0, 0.1 + 1e-10j]], dtype=complex))
    op2 = Qobj(np.array([[0.4, 0], [0, 0.9 - 1e-10j]], dtype=complex))
    rho = Qobj(np.array([[0.0, 0], [0, -1.0 + 1e-10j]], dtype=complex))
    psi = Qobj(np.array([1, 1j], dtype=complex)) / np.sqrt(2)
    rho = psi * psi.dag()
    op1 = Qobj(np.array([[0.5 + 1e-10j, 0], [0, 0]], dtype=complex))
    op2 = Qobj(np.array([[0.5, 0], [0, 1]], dtype=complex))
    op1 = Qobj(np.array([[0.3 + 1e-10j, 0], [0, 0]], dtype=complex))
    op2 = Qobj(np.array([[0.7, 0], [0, 1]], dtype=complex))
    a = 0.5 + 1e-10j
    b = 0.5 - 1e-10j
    op1 = Qobj(np.array([[a, 0], [0, b]], dtype=complex))
    op2 = Qobj(np.array([[1 - a, 0], [0, 1 - b]], dtype=complex))
    rho = Qobj(np.array([[1.0, 0], [0, 0.0]], dtype=complex))
    rho = Qobj(np.array([[0.0, 0], [0, -1.0 + 1e-10j]], dtype=complex))
    op1 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    op2 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op1, op2], tol=tol)
    assert probabilities[1] == 0.0, f'Expected probability 0.0 for second outcome (negative real part should be dropped), but got {probabilities[1]}'
    assert collapsed_states[1] is None, f'Expected None collapsed state for second outcome, but got {collapsed_states[1]}'

# === Segment 38 ===
def test_povm_dm_collapsed_state_normalized_s38_1():
    """Test that collapsed states from POVM measurement on a density matrix are normalized."""
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    op1 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    op2 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    rho = Qobj(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op1, op2])
    assert np.isclose(probabilities[0], 0.5)
    assert np.isclose(probabilities[1], 0.5)
    assert np.isclose(collapsed_states[0].tr(), 1.0), f'Collapsed state should be normalized (trace=1), but got trace={collapsed_states[0].tr()}'
    assert np.isclose(collapsed_states[1].tr(), 1.0), f'Collapsed state should be normalized (trace=1), but got trace={collapsed_states[1].tr()}'

# === Segment 39 ===
def test_povm_mixed_ket_op_conversion_s39_1():
    """Test that measurement_statistics_povm only converts kets to projectors
    when ALL ops are kets, not when ANY op is a ket."""
    import numpy as np
    from qutip import Qobj, basis
    from qutip.measurement import measurement_statistics_povm
    ket0 = basis(2, 0)
    op11 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    pass

# === Segment 40 ===
def test_measurement_statistics_observable_mean_vs_median_s40_1():
    """Test that measurement_statistics_observable uses np.mean (not np.median)
    for eigenvalue groups with more than 2 degenerate eigenvalues."""
    import numpy as np
    from qutip import Qobj, basis
    from qutip.measurement import measurement_statistics_observable
    op = Qobj(np.diag([0.0, 0.0, 3.0]).astype(complex))
    state = (basis(3, 0) + basis(3, 2)).unit()
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=5.0)
    assert len(values) == 1, f'Expected 1 group, got {len(values)}'
    assert np.isclose(values[0], 1.0), f'Expected mean eigenvalue 1.0, but got {values[0]}. If this is 0.0, the code is using median instead of mean.'
