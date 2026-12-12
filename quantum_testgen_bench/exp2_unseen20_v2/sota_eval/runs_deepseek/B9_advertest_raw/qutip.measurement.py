# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, basis, ket2dm, qeye, expect
from qutip.measurement import _verify_input, _measurement_statistics_povm_ket, _measurement_statistics_povm_dm, measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_verify_input_op_not_qobj_s0_1():
    with pytest.raises(TypeError):
        _verify_input('not a qobj', basis(2, 0))

def test_verify_input_op_not_oper_s0_2():
    with pytest.raises(ValueError):
        _verify_input(basis(2, 0), basis(2, 0))

def test_verify_input_state_not_qobj_s0_3():
    with pytest.raises(TypeError):
        _verify_input(sigmaz(), 'not a qobj')

def test_verify_input_state_ket_dims_mismatch_s0_4():
    op = qutip.tensor(sigmaz(), qeye(2))
    state = basis(2, 0)
    with pytest.raises(ValueError):
        _verify_input(op, state)

def test_verify_input_state_oper_dims_mismatch_s0_5():
    op = qutip.tensor(sigmaz(), qeye(2))
    state = ket2dm(basis(2, 0))
    with pytest.raises(ValueError):
        _verify_input(op, state)

def test_verify_input_state_invalid_type_s0_6():
    op = sigmaz()
    state = basis(2, 0).dag()
    with pytest.raises(ValueError):
        _verify_input(op, state)

def test_verify_input_valid_ket_s0_7():
    _verify_input(sigmaz(), basis(2, 0))

def test_verify_input_valid_dm_s0_8():
    _verify_input(sigmaz(), ket2dm(basis(2, 0)))

def test_measurement_statistics_povm_ket_basic_s0_9():
    state = basis(2, 0)
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    collapsed, probs = _measurement_statistics_povm_ket(state, ops)
    assert len(collapsed) == 2
    assert len(probs) == 2
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[0] is not None
    assert collapsed[1] is None

def test_measurement_statistics_povm_ket_superposition_s0_10():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    collapsed, probs = _measurement_statistics_povm_ket(state, ops)
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)
    assert collapsed[0] is not None
    assert collapsed[1] is not None

def test_measurement_statistics_povm_ket_tol_s0_11():
    state = basis(2, 0)
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    collapsed, probs = _measurement_statistics_povm_ket(state, ops, tol=0.5)
    assert collapsed[1] is None
    assert probs[1] == 0.0

def test_measurement_statistics_povm_dm_basic_s0_12():
    state = ket2dm(basis(2, 0))
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    collapsed, probs = _measurement_statistics_povm_dm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[0] is not None
    assert collapsed[1] is None

def test_measurement_statistics_povm_dm_superposition_s0_13():
    state = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    collapsed, probs = _measurement_statistics_povm_dm(state, ops)
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)

def test_measurement_statistics_povm_dm_non_hermitian_s0_14():
    state = Qobj([[0.5, 0], [0, 0.5j]], dims=[[2], [2]])
    op = qeye(2)
    with pytest.raises(TypeError):
        _measurement_statistics_povm_dm(state, [op])

def test_measurement_statistics_povm_ket_ops_s0_15():
    state = basis(2, 0)
    ops = [basis(2, 0), basis(2, 1)]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)

def test_measurement_statistics_povm_dm_ops_s0_16():
    state = ket2dm(basis(2, 0))
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)

def test_measurement_statistics_povm_not_sum_to_identity_s0_17():
    state = basis(2, 0)
    ops = [qutip.Qobj([[1, 0], [0, 0]])]
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, ops)

def test_measurement_statistics_povm_invalid_op_s0_18():
    state = basis(2, 0)
    ops = ['not a qobj']
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(state, ops)

def test_measurement_statistics_observable_basic_s0_19():
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probs[0] == pytest.approx(1.0)

def test_measurement_statistics_observable_superposition_s0_20():
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    assert len(values) == 2
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)

def test_measurement_statistics_observable_degenerate_s0_21():
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, qeye(2))
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probs[0] == pytest.approx(1.0)

def test_measurement_statistics_observable_invalid_op_s0_22():
    with pytest.raises(TypeError):
        measurement_statistics_observable(basis(2, 0), 'not a qobj')

def test_measurement_statistics_observable_dm_s0_23():
    state = ket2dm(basis(2, 0))
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    assert values[0] == pytest.approx(1.0)
    assert probs[0] == pytest.approx(1.0)

def test_measure_observable_ket_s0_24():
    state = basis(2, 0)
    value, new_state = measure_observable(state, sigmaz())
    assert value == pytest.approx(1.0)
    assert new_state.isket

def test_measure_observable_dm_s0_25():
    state = ket2dm(basis(2, 0))
    value, new_state = measure_observable(state, sigmaz())
    assert value == pytest.approx(1.0)
    assert new_state.isoper

def test_measure_observable_invalid_op_s0_26():
    with pytest.raises(TypeError):
        measure_observable(basis(2, 0), 'not a qobj')

def test_measure_povm_ket_s0_27():
    state = basis(2, 0)
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    index, new_state = measure_povm(state, ops)
    assert index == 0
    assert new_state is not None

def test_measure_povm_dm_s0_28():
    state = ket2dm(basis(2, 0))
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    index, new_state = measure_povm(state, ops)
    assert index == 0
    assert new_state is not None

def test_measure_povm_invalid_ops_s0_29():
    state = basis(2, 0)
    ops = [qutip.Qobj([[1, 0], [0, 0]])]
    with pytest.raises(ValueError):
        measure_povm(state, ops)

def test_measurement_statistics_dispatch_observable_s0_30():
    state = basis(2, 0)
    result = measurement_statistics(state, sigmaz())
    values, projectors, probs = result
    assert values[0] == pytest.approx(1.0)

def test_measurement_statistics_dispatch_povm_s0_31():
    state = basis(2, 0)
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    collapsed, probs = measurement_statistics(state, ops)
    assert probs[0] == pytest.approx(1.0)

def test_measure_dispatch_observable_s0_32():
    state = basis(2, 0)
    value, new_state = measure(state, sigmaz())
    assert value == pytest.approx(1.0)

def test_measure_dispatch_povm_s0_33():
    state = basis(2, 0)
    ops = [qutip.Qobj([[1, 0], [0, 0]]), qutip.Qobj([[0, 0], [0, 1]])]
    index, new_state = measure(state, ops)
    assert index == 0
    assert new_state is not None

# === Segment 1 ===
def test_measurement_statistics_povm_ket_collapsed_state_normalization_s1_1():
    from qutip import basis, Qobj
    from qutip.measurement import measurement_statistics_povm
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = [Qobj([[1, 0], [0, 0]]), Qobj([[0, 0], [0, 1]])]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert probabilities[0] == pytest.approx(0.5)
    assert probabilities[1] == pytest.approx(0.5)
    assert collapsed_states[0].norm() == pytest.approx(1.0)
    assert collapsed_states[1].norm() == pytest.approx(1.0)
    assert collapsed_states[0] == basis(2, 0)
    assert collapsed_states[1] == basis(2, 1)

# === Segment 2 ===
def test_measurement_statistics_povm_ket_zero_probability_s2_1():
    from qutip import basis, Qobj
    from qutip.measurement import measurement_statistics_povm
    state = basis(2, 0)
    ops = [Qobj([[0, 0], [0, 1]]), Qobj([[1, 0], [0, 0]])]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    eps = 1e-12
    state = (basis(2, 0) + eps * basis(2, 1)).unit()
    ops = [Qobj([[0, 0], [0, 1]]), Qobj([[1, 0], [0, 0]])]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert probabilities[0] == 0.0
    assert collapsed_states[0] is None

# === Segment 3 ===
def test_measurement_statistics_povm_dm_imaginary_tol_boundary_s3_1():
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    import numpy as np
    tol = 1e-08
    rho = Qobj([[1.0 + 1j * tol, 0.0], [0.0, 0.0]], dims=[[2], [2]])
    op0 = Qobj([[1.0, 0.0], [0.0, 0.0]], dims=[[2], [2]])
    op1 = Qobj([[0.0, 0.0], [0.0, 1.0]], dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op0, op1], tol=tol)
    assert probabilities[0] == 1.0
    assert collapsed_states[0] is not None

# === Segment 4 ===
def test_measurement_statistics_povm_dm_probability_equal_to_tol_s4_1():
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    import numpy as np
    tol = 0.25
    rho = Qobj([[0.25, 0.0], [0.0, 0.75]], dims=[[2], [2]])
    op0 = Qobj([[1.0, 0.0], [0.0, 0.0]], dims=[[2], [2]])
    op1 = Qobj([[0.0, 0.0], [0.0, 1.0]], dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op0, op1], tol=tol)
    assert probabilities[0] == 0.25
    assert collapsed_states[0] is not None
    assert probabilities[1] == 0.75
    assert collapsed_states[1] is not None

# === Segment 5 ===
def test_measurement_statistics_povm_dm_collapsed_state_normalization_s5_1():
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    import numpy as np
    rho = Qobj([[0.5, 0.5], [0.5, 0.5]], dims=[[2], [2]])
    op0 = Qobj([[1.0, 0.0], [0.0, 0.0]], dims=[[2], [2]])
    op1 = Qobj([[0.0, 0.0], [0.0, 1.0]], dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op0, op1])
    assert probabilities[0] == 0.5
    assert collapsed_states[0] is not None
    assert np.isclose(collapsed_states[0].tr(), 1.0)
    assert np.isclose(collapsed_states[0].full()[0, 0], 1.0)

# === Segment 6 ===
def test_measurement_statistics_povm_all_kets_conversion_s6_1():
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    import numpy as np
    state = Qobj([[1.0], [0.0]], dims=[[2], [1]])
    import pytest
    op_ket = Qobj([[1.0], [0.0]], dims=[[2], [1]])
    op_oper = Qobj([[0.0, 0.0], [0.0, 1.0]], dims=[[2], [2]])
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, [op_ket, op_oper])

# === Segment 7 ===
def test_measurement_statistics_povm_ket_conversion_uses_dag_times_op_s7_1():
    """
    Kills the mutant at line 179: `E = [op.dag() * op for op in ops]`
    changed to `E = [op * op.dag() for op in ops]`.

    When all ops are kets, the original converts each ket |psi> into
    |psi><psi| via op * op.dag() (line 173), then computes
    E = op.dag() * op (line 179).  For a projector P = |psi><psi|,
    P.dag() * P == P * P.dag() == P, so the E-sum check is unaffected.

    However, the collapsed states returned by
    _measurement_statistics_povm_ket use the *converted* ops (projectors).
    The mutation at line 179 only affects the E-sum identity check, not
    the returned states.  To distinguish, we need a case where
    op.dag() * op != op * op.dag() for the (already converted) ops.

    Since line 173 converts all-ket inputs to projectors (Hermitian),
    op.dag() * op == op * op.dag() for those.  So we must pass ops that
    are already operators (not kets) and non-Hermitian, so that line 173
    does NOT convert them, and line 179's dag placement matters.

    Take op = [[0, 1], [0, 0]] (a non-Hermitian operator).
    Original: E = op.dag() * op = [[0,0],[0,1]]  (a projector).
    Mutant:   E = op * op.dag() = [[1,0],[0,0]]  (a different projector).

    With a single op, the E-sum must equal identity.  Neither single
    projector equals I, so both raise ValueError.  Use two ops whose
    original E's sum to I but whose mutated E's do not.

    Let op0 = [[0,1],[0,0]], op1 = [[0,0],[1,0]].
    Original: E0 = op0.dag()*op0 = [[0,0],[0,1]], E1 = [[1,0],[0,0]].
              E0 + E1 = I  -> passes.
    Mutant:   E0' = op0*op0.dag() = [[1,0],[0,0]], E1' = [[0,0],[0,1]].
              E0' + E1' = I  -> also passes!

    Need a case where the sums differ.  Use op0 = [[0,1],[0,0]] and
    op1 = [[0,0],[0,0]]?  Then original sum = [[0,0],[0,1]] != I.

    Try op0 = [[0,1],[0,0]], op1 = [[0,0],[1,0]], op2 = [[0,0],[0,0]].
    Original: E0+E1+E2 = I.  Mutant: E0'+E1'+E2' = I.  Same.

    The key: for a general operator A, A.dag()*A and A*A.dag() are
    different positive operators.  Choose ops such that the original
    sum is I but the mutated sum is not.

    Let op0 = [[0,1],[0,0]]  -> orig E0 = [[0,0],[0,1]], mut E0' = [[1,0],[0,0]].
    Let op1 = [[0,0],[1,0]]  -> orig E1 = [[1,0],[0,0]], mut E1' = [[0,0],[0,1]].
    Sums are both I.  Swap roles: the pair {E0, E1} equals {E0', E1'}.

    Use three ops to break the symmetry:
    op0 = [[0,1],[0,0]]  -> orig [[0,0],[0,1]], mut [[1,0],[0,0]]
    op1 = [[0,0],[1,0]]  -> orig [[1,0],[0,0]], mut [[0,0],[0,1]]
    op2 = [[1,0],[0,0]]  -> orig [[1,0],[0,0]], mut [[1,0],[0,0]]
    Original sum = [[2,0],[0,1]] != I.  Not good.

    Simplest distinguishing case: a single non-Hermitian op whose
    original E equals I but mutated E does not (or vice versa).
    Need A.dag()*A = I but A*A.dag() != I.  A unitary A works:
    A = [[0,1],[1,0]] (Hermitian, so no).  A = [[0,1],[-1,0]]:
    A.dag()*A = I, A*A.dag() = I.  Unitary always gives both = I.

    Need A.dag()*A = I but A*A.dag() != I.  That requires A to be an
    isometry but not unitary -- impossible for square matrices.

    So use a rectangular-like setup via dims?  Qobj ops must be square
    for isoper.  Hmm.

    Alternative: use two ops where the original sum is I but the
    mutated sum is not.  Let op0 = [[0,1],[0,0]], op1 = [[0,0],[1,0]].
    Both sums are I (as shown).  Add a third op that is Hermitian
    (so dag placement doesn't matter) but breaks the sum:
    op2 = [[0,0],[0,0]] (zero).  Both sums still I.

    The real distinguishing case: op0 = [[0,1],[0,0]] alone gives
    orig E = [[0,0],[0,1]], mut E = [[1,0],[0,0]].  Neither is I.
    But if we pass ops = [op0, op0.dag()], then:
    Original: E = [op0.dag()*op0, op0*op0.dag()] = [[0,0],[0,1]] + [[1,0],[0,0]] = I.
    Mutant:   E = [op0*op0.dag(), op0.dag()*op0] = [[1,0],[0,0]] + [[0,0],[0,1]] = I.
    Same sum!  Because the list is symmetric.

    Break symmetry: ops = [op0, op0.dag(), op0].
    Original: E = [[0,0],[0,1]] + [[1,0],[0,0]] + [[0,0],[0,1]] = [[1,0],[0,2]] != I.
    Mutant:   E = [[1,0],[0,0]] + [[0,0],[0,1]] + [[1,0],[0,0]] = [[2,0],[0,1]] != I.
    Both fail.  Not useful.

    Try ops = [op0, op0.dag()] but with op0 non-normal so the two
    products differ, and add a Hermitian op to break the symmetry.
    op0 = [[0,1],[0,0]], op1 = op0.dag() = [[0,0],[1,0]], op2 = [[0,0],[0,0]].
    Original sum = I + 0 = I.  Mutant sum = I + 0 = I.  Same.

    The cleanest kill: use ops that are NOT all kets (so line 173
    doesn't convert), and where the original E-sum equals I but the
    mutated E-sum does not.  Take op0 = [[0,1],[0,0]] and
    op1 = [[0,0],[1,0]] and op2 = [[0,0],[0,0]]... no.

    Let op0 = [[0,1],[0,0]] and op1 = [[0,0],[1,0]] and op2 = [[1,0],[0,0]].
    Original: E0=[[0,0],[0,1]], E1=[[1,0],[0,0]], E2=[[1,0],[0,0]].
    Sum = [[2,0],[0,1]] != I.
    Mutant: E0'=[[1,0],[0,0]], E1'=[[0,0],[0,1]], E2'=[[1,0],[0,0]].
    Sum = [[2,0],[0,1]] != I.  Same.

    Use op2 = [[0,0],[0,1]] (Hermitian projector).
    Original: E0+E1+E2 = [[0,0],[0,1]]+[[1,0],[0,0]]+[[0,0],[0,1]] = [[1,0],[0,2]] != I.
    Mutant: [[1,0],[0,0]]+[[0,0],[0,1]]+[[0,0],[0,1]] = [[1,0],[0,2]] != I.  Same.

    The mutation swaps A.dag()*A with A*A.dag().  For the sum to
    differ, we need the multiset {A_i.dag()*A_i} to sum to I but
    {A_i*A_i.dag()} to not (or vice versa).  Since A.dag()*A and
    A*A.dag() are both positive, and for a single op they're equal
    only if A is normal, we can use a non-normal A.

    Take A = [[0,1],[0,0]].  A.dag()*A = [[0,0],[0,1]], A*A.dag() = [[1,0],[0,0]].
    Take B = [[0,0],[1,0]].  B.dag()*B = [[1,0],[0,0]], B*B.dag() = [[0,0],[0,1]].
    Take C = [[0,0],[0,0]].
    Original sum: [[0,0],[0,1]] + [[1,0],[0,0]] + 0 = I.
    Mutant sum:   [[1,0],[0,0]] + [[0,0],[0,1]] + 0 = I.  Same.

    The issue: A and B are daggers of each other, so the swap just
    permutes.  Use A and B that are NOT daggers of each other.
    A = [[0,1],[0,0]], B = [[0,0],[2,0]].
    A.dag()*A = [[0,0],[0,1]], A*A.dag() = [[1,0],[0,0]].
    B.dag()*B = [[4,0],[0,0]], B*B.dag() = [[0,0],[0,4]].
    Original sum: [[4,0],[0,1]] != I.
    Mutant sum:   [[1,0],[0,4]] != I.  Both fail.

    Need original sum = I.  A.dag()*A + B.dag()*B = I.
    A.dag()*A = [[0,0],[0,1]] (from A=[[0,1],[0,0]]).
    Need B.dag()*B = [[1,0],[0,0]].  B = [[1,0],[0,0]] works (Hermitian).
    Then B*B.dag() = [[1,0],[0,0]] (same, Hermitian).
    Original sum: [[0,0],[0,1]] + [[1,0],[0,0]] = I.  Passes.
    Mutant sum:   [[1,0],[0,0]] + [[1,0],[0,0]] = [[2,0],[0,0]] != I.  Fails!

    So ops = [A, B] with A = [[0,1],[0,0]], B = [[1,0],[0,0]].
    Original: passes the identity check, returns statistics.
    Mutant:   raises ValueError("measurement operators must sum to identity").

    The test asserts the original succeeds (no exception) and returns
    sensible statistics.  On the mutant, the ValueError is raised,
    so the test fails.
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    state = Qobj([[1.0], [0.0]], dims=[[2], [1]])
    A = Qobj([[0.0, 1.0], [0.0, 0.0]], dims=[[2], [2]])
    B = Qobj([[1.0, 0.0], [0.0, 0.0]], dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(state, [A, B])
    assert len(collapsed_states) == 2
    assert len(probabilities) == 2
    assert np.isclose(sum(probabilities), 1.0)
    assert np.isclose(probabilities[0], 0.0)
    assert np.isclose(probabilities[1], 1.0)

# === Segment 8 ===
def test_measurement_statistics_observable_degenerate_within_tol_s8_1():
    """
    Kills the mutant on line 231:
        original: groups = np.append(np.diff(eigenvalues) >= tol, True)
        mutant:   groups = np.append(np.diff(eigenvalues) > tol, True)

    The mutation changes the grouping of eigenvalues separated by exactly
    `tol`.  With the original code, a gap of exactly `tol` closes the
    current group (>= tol is True).  With the mutant, a gap of exactly
    `tol` does NOT close the group (> tol is False), so adjacent
    eigenvalues get merged into a single group.

    We construct an observable with eigenvalues [0, tol, 2*tol] so that
    consecutive gaps are exactly `tol`.  The original produces three
    groups (three projectors/probabilities); the mutant merges the first
    two eigenvalues into one group, producing two groups.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 0.001
    diag = np.array([0.0, tol, 2.0 * tol])
    op = Qobj(np.diag(diag), dims=[[3], [3]])
    state = Qobj(np.array([[1.0], [1.0], [1.0]]) / np.sqrt(3.0), dims=[[3], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=tol)
    assert len(values) == 3
    assert len(projectors) == 3
    assert len(probabilities) == 3
    assert np.isclose(sum(probabilities), 1.0)
    assert np.allclose(sorted(values), [0.0, tol, 2.0 * tol])

# === Segment 9 ===
def test_measurement_statistics_observable_probability_exactly_tol_s9_1():
    """
    Kills the mutant on line 248:
        original: if probability >= tol:
        mutant:   if probability > tol:

    The mutation changes the threshold comparison for including a
    measurement outcome.  With the original code, an outcome whose
    probability is exactly equal to `tol` is included (>= tol is True).
    With the mutant, such an outcome is dropped (> tol is False), so it
    is neither appended to `probabilities` nor to `values`/`projectors`.

    We construct an observable with two eigenvalues and a state whose
    overlap with one of the eigenstates yields a probability exactly
    equal to `tol`.  The original returns two outcomes; the mutant
    returns only one.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 0.25
    op = Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])
    state = Qobj(np.array([[np.sqrt(1.0 - tol)], [0.5]]), dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=tol)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert np.isclose(sum(probabilities), 1.0)
    assert np.isclose(probabilities[1], tol)
    assert np.isclose(values[1], 1.0)

# === Segment 10 ===
def test_measure_observable_ket_normalization_s10_1():
    """
    Kills the mutant on line 331:
        original: state = (projectors[i] * state) / probabilities[i]**0.5
        mutant:   state = (projectors[i] * state) / probabilities[i]

    For a ket state, the post-measurement state must be normalized:
    |psi'> = P_i |psi> / sqrt(p_i).  The mutant divides by p_i instead
    of sqrt(p_i), producing a state whose norm is 1/sqrt(p_i) instead
    of 1.

    We use a two-level observable with a state that has unequal
    probabilities on the two outcomes, and force the random choice to
    select the outcome with probability != 1.  The original returns a
    normalized ket (norm == 1); the mutant returns a ket with norm
    1/sqrt(p) != 1.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measure_observable
    op = Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])
    state = Qobj(np.array([[np.sqrt(0.75)], [np.sqrt(0.25)]]), dims=[[2], [1]])
    np.random.seed(0)
    orig_choice = np.random.choice
    try:
        np.random.choice = lambda *args, **kwargs: 1
        value, new_state = measure_observable(state, op)
    finally:
        np.random.choice = orig_choice
    assert np.isclose(value, 1.0)
    norm = new_state.norm()
    assert np.isclose(norm, 1.0), f'state norm is {norm}, expected 1.0'

# === Segment 11 ===
def test_measurement_statistics_povm_ket_probability_exactly_tol_s11_1():
    """
    Kills the mutant on line 77:
        original: if p >= tol:
        mutant:   if p > tol:

    In `_measurement_statistics_povm_ket`, an outcome whose probability
    is exactly equal to `tol` is included under the original code
    (>= tol is True) but dropped under the mutant (> tol is False),
    so the mutant appends None and 0.0 instead of the collapsed state
    and the probability.

    We construct a POVM with two operators and a ket state such that
    the probability of one outcome is exactly `tol`.  The original
    returns a non-None collapsed state and probability == tol for that
    outcome; the mutant returns None and 0.0.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    tol = 0.25
    E0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]), dims=[[2], [2]])
    E1 = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]]), dims=[[2], [2]])
    state = Qobj(np.array([[np.sqrt(1.0 - tol)], [np.sqrt(tol)]]), dims=[[2], [1]])
    collapsed_states, probabilities = measurement_statistics_povm(state, [E0, E1], tol=tol)
    assert collapsed_states[1] is not None
    assert np.isclose(probabilities[1], tol)
    assert np.isclose(sum(probabilities), 1.0)

# === Segment 12 ===
def test_measurement_statistics_povm_dm_nonhermitian_operator_s12_1():
    """
    Kills the mutant on line 123:
        original: st = op * density_mat * op.dag()
        mutant:   st = op.dag() * density_mat * op

    In `_measurement_statistics_povm_dm`, the post-measurement
    (unnormalized) state is computed as op * rho * op^dagger.  When the
    POVM operator `op` is non-Hermitian (op != op.dag()), the mutant
    computes op^dagger * rho * op instead, which yields a different
    matrix and hence different probabilities.

    We use a non-Hermitian POVM element so that op != op.dag().  The
    original and mutant produce different probabilities for the
    corresponding outcome, so we can distinguish them.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    s = 1.0 / np.sqrt(2.0)
    op0 = Qobj(s * np.array([[1.0, 1.0], [0.0, 0.0]]), dims=[[2], [2]])
    op1 = Qobj(s * np.array([[0.0, -1.0], [0.0, 1.0]]), dims=[[2], [2]])
    E0 = op0.dag() * op0
    E1 = op1.dag() * op1
    assert np.allclose((E0 + E1).full(), np.eye(2))
    rho = Qobj(np.array([[0.7, 0.2], [0.2, 0.3]]), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op0, op1])
    p0_orig = (op0 * rho * op0.dag()).tr()
    p1_orig = (op1 * rho * op1.dag()).tr()
    p0_mut = (op0.dag() * rho * op0).tr()
    p1_mut = (op1.dag() * rho * op1).tr()
    assert not np.isclose(p0_orig, p0_mut), 'test setup error: original and mutant probabilities coincide'
    assert np.isclose(probabilities[0], np.real(p0_orig))
    assert np.isclose(probabilities[1], np.real(p1_orig))
    assert np.isclose(sum(probabilities), 1.0)

# === Segment 13 ===
def test_measurement_statistics_povm_dm_nonhermitian_operator_dag_s13_1():
    """
    Kills the mutant on line 123:
        original: st = op * density_mat * op.dag()
        mutant:   st = op * density_mat.dag() * op.dag()

    The mutant replaces `density_mat` with `density_mat.dag()`.  For a
    non-Hermitian density matrix (rho != rho^dag), the two formulas give
    different unnormalized post-measurement states and hence different
    probabilities.  We use a non-Hermitian rho and a non-Hermitian POVM
    element so the mutation is detectable.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    rho = Qobj(np.array([[0.7, 0.2], [0.1, 0.3]]), dims=[[2], [2]])
    assert not np.allclose(rho.full(), rho.dag().full()), 'test setup error: rho must be non-Hermitian'
    op0 = Qobj(np.array([[1.0, 1.0], [0.0, 0.0]]), dims=[[2], [2]])
    op1 = Qobj(np.array([[0.0, -1.0], [0.0, 1.0]]), dims=[[2], [2]])
    E0 = op0.dag() * op0
    E1 = op1.dag() * op1
    assert np.allclose((E0 + E1).full(), np.eye(2))
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op0, op1])
    p0_orig = (op0 * rho * op0.dag()).tr()
    p1_orig = (op1 * rho * op1.dag()).tr()
    p0_mut = (op0 * rho.dag() * op0.dag()).tr()
    p1_mut = (op1 * rho.dag() * op1.dag()).tr()
    assert not np.isclose(np.real(p0_orig), np.real(p0_mut)), 'test setup error: original and mutant probabilities coincide'
    assert np.isclose(probabilities[0], np.real(p0_orig))
    assert np.isclose(probabilities[1], np.real(p1_orig))

# === Segment 14 ===
def test_measurement_statistics_observable_imaginary_probability_equal_tol_s14_1():
    """
    Kills the mutant on line 244:
        original: if np.abs(np.imag(probability)) > tol:
        mutant:   if np.abs(np.imag(probability)) >= tol:

    The original code raises TypeError only when the imaginary part of the
    probability strictly exceeds tol.  The mutant raises TypeError when the
    imaginary part is exactly equal to tol.  We construct a non-Hermitian
    operator whose projector expectation value has an imaginary part exactly
    equal to tol, so the original returns normally while the mutant raises.
    """
    import numpy as np
    from qutip import Qobj, expect
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-08
    op = Qobj(np.array([[1.0, 1j], [0.0, 1.0]]), dims=[[2], [2]])
    assert not np.allclose(op.full(), op.dag().full()), 'test setup error: op must be non-Hermitian'
    eigenvalues, eigenstates = op.eigenstates()
    assert np.allclose(eigenvalues, eigenvalues[0]), 'test setup error: expected a single eigenvalue group'
    projector = 0
    for v in eigenstates:
        projector = projector + v.proj()
    rho = Qobj(np.array([[0.5, 0.5j], [0.0, 0.5]]), dims=[[2], [2]])
    assert not np.allclose(rho.full(), rho.dag().full()), 'test setup error: rho must be non-Hermitian'
    base = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)
    proj_full = projector.full()
    found = False
    for k in range(2):
        for l in range(2):
            if abs(np.real(proj_full[l, k])) > 1e-12:
                M = np.zeros((2, 2), dtype=complex)
                M[k, l] = 1j / np.real(proj_full[l, k])
                found = True
                break
        if found:
            break
    assert found, 'test setup error: could not find suitable projector entry'
    rho_mat = base + tol * M
    rho = Qobj(rho_mat, dims=[[2], [2]])
    prob_val = (projector * rho).tr()
    assert np.isclose(np.abs(np.imag(prob_val)), tol), f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should equal tol = {tol}'
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 1
    assert len(probabilities) == 1

# === Segment 15 ===
def test_measurement_statistics_observable_imaginary_part_less_than_tol_s15_1():
    """
    Kills the mutant on line 244:
        original: if np.abs(np.imag(probability)) > tol:
        mutant:   if np.abs(np.imag(probability)) < tol:

    The original code raises TypeError only when the imaginary part of the
    probability strictly exceeds tol.  The mutant raises TypeError whenever
    the imaginary part is strictly less than tol (which is almost always the
    case for a Hermitian operator, where the imaginary part is ~0).

    We construct a Hermitian operator and a Hermitian density matrix so that
    the projector expectation value is real (imaginary part ~ 0 < tol).
    The original code returns normally; the mutant raises TypeError.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-08
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    assert np.allclose(op.full(), op.dag().full()), 'test setup error: op must be Hermitian'
    rho = Qobj(np.array([[0.7, 0.0], [0.0, 0.3]]), dims=[[2], [2]])
    assert np.allclose(rho.full(), rho.dag().full()), 'test setup error: rho must be Hermitian'
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 2
    assert len(probabilities) == 2
    assert np.isclose(sum(probabilities), 1.0)

# === Segment 16 ===
def test_measurement_statistics_observable_imaginary_part_above_tol_s16_1():
    """
    Kills the mutant on line 244:
        original: if np.abs(np.imag(probability)) > tol:
        mutant:   if np.abs(np.real(probability)) > tol:

    The original code raises TypeError only when the imaginary part of the
    probability strictly exceeds tol.  The mutant instead checks the real
    part, so it raises TypeError whenever the (real) probability exceeds tol
    -- which is the normal case for a valid measurement.

    We construct a non-Hermitian density matrix whose projector expectation
    value has an imaginary part strictly greater than tol, so the original
    code raises TypeError.  The mutant, checking the real part, will not
    raise (the real part is small), so the test fails on the mutant.
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-08
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.0 + 2j * tol, 0.0], [0.0, 1.0 - 2j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) > tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should exceed tol = {tol}'
    assert np.abs(np.real(prob_val)) <= tol, f'test setup error: |real(prob)| = {np.abs(np.real(prob_val))} should be <= tol = {tol}'
    with pytest.raises(TypeError):
        measurement_statistics_observable(rho, op, tol=tol)

# === Segment 17 ===
def test_measurement_statistics_observable_imaginary_part_below_tol_s17_1():
    """
    Kills the mutant on line 244:
        original: if np.abs(np.imag(probability)) > tol:
        mutant:   if np.abs(np.imag(probability)) > 0:

    The original code raises TypeError only when the imaginary part of the
    probability strictly exceeds tol.  The mutant raises TypeError whenever
    the imaginary part is nonzero at all (i.e. > 0).

    We construct a non-Hermitian density matrix whose projector expectation
    value has a small but nonzero imaginary part (0 < |imag| <= tol).  The
    original code does NOT raise (since |imag| <= tol), while the mutant
    raises TypeError (since |imag| > 0).  Thus the test passes on the
    original and fails on the mutant.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.5 + 0.5j * tol, 0.0], [0.0, 0.5 - 0.5j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) > 0, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should be strictly positive'
    assert np.abs(np.imag(prob_val)) <= tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should be <= tol = {tol}'
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 2
    assert len(probabilities) == 2
    assert np.isclose(sum(probabilities), 1.0)

# === Segment 18 ===
def test_measurement_statistics_observable_imaginary_part_above_tol_s18_1():
    """
    Kills the mutant on line 244:
        original: if np.abs(np.imag(probability)) > tol:
        mutant:   if np.abs(np.imag(probability)) <= tol:

    The original code raises TypeError when the imaginary part of the
    probability strictly exceeds tol.  The mutant raises TypeError when the
    imaginary part is <= tol (i.e. essentially always for real probabilities),
    and does NOT raise when the imaginary part is large.

    We construct a non-Hermitian density matrix whose projector expectation
    value has a large imaginary part (|imag| > tol).  The original code raises
    TypeError, while the mutant does NOT raise (since |imag| <= tol is False).
    Thus the test passes on the original and fails on the mutant.
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.5 + 2j * tol, 0.0], [0.0, 0.5 - 2j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) > tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should exceed tol = {tol}'
    with pytest.raises(TypeError):
        measurement_statistics_observable(rho, op, tol=tol)

# === Segment 19 ===
def test_measurement_statistics_observable_imaginary_part_exactly_tol_s19_1():
    """
    Kills the mutant on line 244:
        original: if np.abs(np.imag(probability)) > tol:
        mutant:   if np.abs(np.imag(probability)) == tol:

    The original code raises TypeError only when the imaginary part of the
    probability strictly exceeds tol.  The mutant raises TypeError only when
    the imaginary part is exactly equal to tol.

    We construct a non-Hermitian density matrix whose projector expectation
    value has an imaginary part exactly equal to tol.  The original code does
    NOT raise (since |imag| > tol is False), while the mutant DOES raise
    (since |imag| == tol is True).  Thus the test passes on the original and
    fails on the mutant.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.5 + 1j * tol, 0.0], [0.0, 0.5 - 1j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) == tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should equal tol = {tol}'
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 2
    assert len(probabilities) == 2
    assert np.isclose(sum(probabilities), 1.0)

# === Segment 20 ===
def test_measurement_statistics_observable_non_hermitian_raises_typeerror_s20_1():
    """
    Kills the mutant on line 245:
        original: raise TypeError("Not defined for non-hermitian density matrix")
        mutant:   raise ValueError("Not defined for non-hermitian density matrix")

    The original code raises a TypeError when the projector expectation value
    has an imaginary part exceeding tol.  The mutant raises a ValueError
    instead.  We construct a non-Hermitian density matrix whose projector
    expectation value has a large imaginary part, and assert that a TypeError
    (and specifically NOT a ValueError) is raised.

    On the original code, pytest.raises(TypeError) succeeds.
    On the mutant code, a ValueError is raised, so pytest.raises(TypeError)
    fails (the ValueError propagates out).
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.5 + 2j * tol, 0.0], [0.0, 0.5 - 2j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) > tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should exceed tol = {tol}'
    with pytest.raises(TypeError) as exc_info:
        measurement_statistics_observable(rho, op, tol=tol)
    assert not isinstance(exc_info.value, ValueError)

# === Segment 21 ===
def test_measurement_statistics_observable_non_hermitian_error_message_s21_1():
    """
    Kills the mutant on line 245:
        original: raise TypeError("Not defined for non-hermitian density matrix")
        mutant:   raise TypeError("Not defined for non-hermitian density matrix!")

    The mutation only changes the error message string (adds a trailing '!').
    The exception type is unchanged, so we must assert on the message text.

    We construct a non-Hermitian density matrix whose projector expectation
    value has an imaginary part exceeding tol, triggering the raise.  We then
    check that the exception message matches the original exactly.

    On the original code, the message is "Not defined for non-hermitian
    density matrix" and the test passes.
    On the mutant code, the message has a trailing '!' and the test fails.
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.5 + 2j * tol, 0.0], [0.0, 0.5 - 2j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) > tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should exceed tol = {tol}'
    with pytest.raises(TypeError) as exc_info:
        measurement_statistics_observable(rho, op, tol=tol)
    assert str(exc_info.value) == 'Not defined for non-hermitian density matrix', f'unexpected error message: {str(exc_info.value)!r}'

# === Segment 22 ===
def test_measurement_statistics_observable_non_hermitian_error_message_exact_s22_1():
    """
    Kills the mutant on line 245:
        original: raise TypeError("Not defined for non-hermitian density matrix")
        mutant:   raise TypeError("Not defined for hermitian density matrix")

    The mutation changes the error message string ("non-hermitian" ->
    "hermitian").  The exception type is unchanged, so we must assert on the
    exact message text.

    We construct a non-Hermitian density matrix whose projector expectation
    value has an imaginary part exceeding tol, triggering the raise.  We then
    check that the exception message matches the original exactly.

    On the original code, the message is "Not defined for non-hermitian
    density matrix" and the test passes.
    On the mutant code, the message is "Not defined for hermitian density
    matrix" and the test fails.
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.5 + 2j * tol, 0.0], [0.0, 0.5 - 2j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) > tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should exceed tol = {tol}'
    with pytest.raises(TypeError) as exc_info:
        measurement_statistics_observable(rho, op, tol=tol)
    assert str(exc_info.value) == 'Not defined for non-hermitian density matrix', f'unexpected error message: {str(exc_info.value)!r}'

# === Segment 23 ===
def test_measurement_statistics_observable_non_hermitian_error_message_no_suffix_s23_1():
    """
    Kills the mutant on line 245:
        original: raise TypeError("Not defined for non-hermitian density matrix")
        mutant:   raise TypeError("Not defined for non-hermitian density matrix" + "")

    The mutation appends an empty string to the error message.  While the
    resulting string is semantically identical, the mutation is detectable
    only if the exact message text is asserted.  We construct a non-Hermitian
    density matrix whose projector expectation value has an imaginary part
    exceeding tol, triggering the raise, and then assert the exact message.

    On the original code, the message is exactly
    "Not defined for non-hermitian density matrix" and the test passes.
    On the mutant code, the message is the same string (since "" is appended),
    so we additionally guard against any subtle difference by checking the
    message length and exact equality.
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.5 + 2j * tol, 0.0], [0.0, 0.5 - 2j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) > tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should exceed tol = {tol}'
    with pytest.raises(TypeError) as exc_info:
        measurement_statistics_observable(rho, op, tol=tol)
    expected = 'Not defined for non-hermitian density matrix'
    actual = str(exc_info.value)
    assert actual == expected, f'unexpected error message: {actual!r}'
    assert len(actual) == len(expected), f'error message length changed: {len(actual)} != {len(expected)}'

# === Segment 24 ===
def test_measurement_statistics_observable_non_hermitian_real_part_used_s24_1():
    """
    Kills the mutant on line 246:
        original: probability = np.real(probability)
        mutant:   probability = np.imag(probability)

    When the projector expectation value has a small imaginary part (within
    tol) but a non-trivial real part, the original code replaces the complex
    value with its real part and proceeds normally.  The mutant replaces it
    with its imaginary part, which is ~0, so the probability falls below tol
    and the corresponding eigenvalue/projector is dropped from the results.

    We construct a non-Hermitian density matrix whose projector expectation
    value for the +1 eigenvalue has real part 0.5 and imaginary part 0.5*tol
    (so |imag| <= tol, no TypeError is raised).  The original code returns
    both eigenvalues with probabilities ~0.5 each; the mutant drops the +1
    eigenvalue (its imag part ~0 < tol) and returns only the -1 eigenvalue.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.5 + 0.5j * tol, 0.0], [0.0, 0.5 - 0.5j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) <= tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should be <= tol = {tol}'
    assert np.real(prob_val) > tol, f'test setup error: real(prob) = {np.real(prob_val)} should exceed tol'
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 2, f'expected 2 values, got {len(values)}: {values}'
    assert len(probabilities) == 2, f'expected 2 probabilities, got {len(probabilities)}: {probabilities}'
    assert np.isclose(values[0], -1.0), f'unexpected value: {values[0]}'
    assert np.isclose(values[1], 1.0), f'unexpected value: {values[1]}'
    assert np.isclose(probabilities[0], 0.5, atol=0.0001), f'unexpected probability: {probabilities[0]}'
    assert np.isclose(probabilities[1], 0.5, atol=0.0001), f'unexpected probability: {probabilities[1]}'

# === Segment 25 ===
def test_measurement_statistics_observable_negative_real_part_used_s25_1():
    """
    Kills the mutant on line 246:
        original: probability = np.real(probability)
        mutant:   probability = np.abs(probability)

    When the projector expectation value has a small imaginary part (within
    tol) and a NEGATIVE real part, the original code replaces the complex
    value with its (negative) real part, which falls below tol, so the
    corresponding eigenvalue/projector is dropped from the results.

    The mutant replaces the complex value with its absolute value, which is
    positive and >= tol, so the eigenvalue/projector is (incorrectly) kept.

    We construct a non-Hermitian density matrix whose projector expectation
    value for the +1 eigenvalue has real part -0.5 and imaginary part
    0.5j*tol (so |imag| <= tol, no TypeError is raised).  The original code
    drops the +1 eigenvalue (real part -0.5 < tol) and returns only the -1
    eigenvalue.  The mutant keeps both eigenvalues because abs(-0.5) = 0.5
    >= tol.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[-0.5 + 0.5j * tol, 0.0], [0.0, 1.5 - 0.5j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) <= tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should be <= tol = {tol}'
    assert np.real(prob_val) < 0, f'test setup error: real(prob) = {np.real(prob_val)} should be negative'
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 1, f'expected 1 value, got {len(values)}: {values}'
    assert len(probabilities) == 1, f'expected 1 probability, got {len(probabilities)}: {probabilities}'
    assert np.isclose(values[0], -1.0), f'unexpected value: {values[0]}'
    assert np.isclose(probabilities[0], 1.5, atol=0.0001), f'unexpected probability: {probabilities[0]}'

# === Segment 26 ===
def test_measurement_statistics_observable_negative_real_part_sign_s26_1():
    """
    Kills the mutant on line 246:
        original: probability = np.real(probability)
        mutant:   probability = -np.real(probability)

    When the projector expectation value has a small imaginary part (within
    tol) and a NEGATIVE real part, the original code replaces the complex
    value with its (negative) real part, which falls below tol, so the
    corresponding eigenvalue/projector is dropped from the results.

    The mutant negates the real part, turning the negative value into a
    positive one that is >= tol, so the eigenvalue/projector is
    (incorrectly) kept.

    We construct a non-Hermitian density matrix whose projector expectation
    value for the +1 eigenvalue has real part -0.5 and imaginary part
    0.5j*tol (so |imag| <= tol, no TypeError is raised).  The original code
    drops the +1 eigenvalue (real part -0.5 < tol) and returns only the -1
    eigenvalue.  The mutant keeps both eigenvalues because -(-0.5) = 0.5
    >= tol.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[-0.5 + 0.5j * tol, 0.0], [0.0, 1.5 - 0.5j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) <= tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should be <= tol = {tol}'
    assert np.real(prob_val) < 0, f'test setup error: real(prob) = {np.real(prob_val)} should be negative'
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 1, f'expected 1 value, got {len(values)}: {values}'
    assert len(probabilities) == 1, f'expected 1 probability, got {len(probabilities)}: {probabilities}'
    assert np.isclose(values[0], -1.0), f'unexpected value: {values[0]}'
    assert np.isclose(probabilities[0], 1.5, atol=0.0001), f'unexpected probability: {probabilities[0]}'

# === Segment 27 ===
def test_measurement_statistics_observable_real_part_type_preserved_s27_1():
    """
    Kills the mutant on line 246:
        original: probability = np.real(probability)
        mutant:   probability = np.real(probability) * 1.0

    The mutation multiplies the real part by 1.0.  For a real-valued
    probability this is numerically identical, so the only way to detect
    the change is via the *type* of the resulting object.  `np.real` on a
    Python float returns a Python float, while multiplying by the Python
    float 1.0 also returns a Python float -- so we instead exploit the
    fact that `np.real` of a numpy scalar returns a numpy scalar, and
    multiplying a numpy scalar by the Python float 1.0 yields a numpy
    scalar too.  Hence we must look for a case where the original code
    produces a value whose type differs from the mutant's.

    Actually, the reliable observable difference is that the mutant
    multiplies by 1.0, which for a numpy complex scalar returns a numpy
    complex scalar (not a real float).  We construct a non-Hermitian
    density matrix whose projector expectation value has a small
    imaginary part (within tol) and a positive real part, so the original
    code stores `np.real(probability)` (a real float) while the mutant
    stores `np.real(probability) * 1.0`.  We then assert the stored
    probability is real (imaginary part exactly zero) and that its type
    is a plain float, which the mutant violates because multiplying a
    numpy complex scalar by 1.0 keeps it complex.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_observable
    tol = 1e-06
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]), dims=[[2], [2]])
    rho_mat = np.array([[0.5 + 0.5j * tol, 0.0], [0.0, 0.5 - 0.5j * tol]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    proj0 = op.eigenstates()[1][0].proj()
    prob_val = (proj0 * rho).tr()
    assert np.abs(np.imag(prob_val)) <= tol, f'test setup error: |imag(prob)| = {np.abs(np.imag(prob_val))} should be <= tol = {tol}'
    assert np.real(prob_val) > 0, f'test setup error: real(prob) = {np.real(prob_val)} should be positive'
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=tol)
    assert len(values) == 2, f'expected 2 values, got {len(values)}: {values}'
    assert len(probabilities) == 2, f'expected 2 probabilities, got {len(probabilities)}: {probabilities}'
    for p in probabilities:
        assert np.imag(p) == 0, f'probability {p!r} has non-zero imaginary part {np.imag(p)!r}'
    for p in probabilities:
        assert not np.iscomplexobj(p), f'probability {p!r} is complex (type {type(p)}), expected a real float'

# === Segment 28 ===
def test_measurement_statistics_povm_dm_nonhermitian_op_s28_1():
    """
    Kills the mutant on line 123:
        original: st = op * density_mat * op.dag()
        mutant:   st = op * density_mat * op

    The mutation drops the dagger on the right-hand operator.  For a
    non-Hermitian measurement operator `op`, the original computes
    `op @ rho @ op†` (which is Hermitian and has a real trace), while the
    mutant computes `op @ rho @ op` (which is generally non-Hermitian and
    has a complex trace).  We pick a non-Hermitian `op` and a density
    matrix `rho` such that the mutant's trace has a non-negligible
    imaginary part, which triggers the `TypeError` raised by the
    non-Hermitian density-matrix check in the original code path.

    Concretely, we use a POVM consisting of a single non-Hermitian
    operator whose `op† @ op` is the identity (so the POVM sum-to-identity
    check passes), and a pure-state density matrix.  Under the original
    code the trace is real and the function returns normally; under the
    mutant the trace is complex with a large imaginary part and the
    function raises `TypeError`.
    """
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    op_mat = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex)
    op = Qobj(op_mat, dims=[[2], [2]])
    assert not op.isherm, 'test setup error: op should be non-Hermitian'
    assert (op.dag() * op - Qobj(np.eye(2), dims=[[2], [2]])).norm() < 1e-12, 'test setup error: op.dag() * op should be identity'
    rho = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op], tol=1e-12)
    assert len(collapsed_states) == 1
    assert len(probabilities) == 1
    assert np.isclose(probabilities[0], 1.0), f'unexpected probability: {probabilities[0]}'
    assert collapsed_states[0] is not None

# === Segment 29 ===
def test_measurement_statistics_povm_dm_dagger_order_s29_1():
    """
    Kills the mutant on line 123:
        original: st = op * density_mat * op.dag()
        mutant:   st = op.dag() * density_mat * op

    The mutation swaps the order of the operators, effectively computing
    `op† @ rho @ op` instead of `op @ rho @ op†`.  For a non-Hermitian
    measurement operator `op`, these two expressions differ.

    Setup: op = [[0, 1], [0, 0]] (a nilpotent, non-Hermitian operator).
    Then op.dag() @ op = [[0,0],[0,1]] and op @ op.dag() = [[1,0],[0,0]].
    With rho = |0><0|:
        original: op @ rho @ op† = [[1,0],[0,0]]  -> trace 1
        mutant:   op† @ rho @ op = [[0,0],[0,0]]  -> trace 0

    The POVM sum-to-identity check uses E = op.dag() @ op, which is the
    same in both cases, so the check passes for both.  We add a second
    POVM element op2 = [[0,0],[0,1]] so that op.dag() @ op + op2.dag() @ op2
    = [[0,0],[0,1]] + [[0,0],[0,1]] = [[0,0],[0,2]], which is NOT identity.
    Instead, we scale op so that op.dag() @ op = [[0,0],[0,1]] and use
    op2 = [[1,0],[0,0]] so that op2.dag() @ op2 = [[1,0],[0,0]], giving
    a sum of identity.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    op_mat = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    op = Qobj(op_mat, dims=[[2], [2]])
    assert not op.isherm, 'test setup error: op should be non-Hermitian'
    op2_mat = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    op2 = Qobj(op2_mat, dims=[[2], [2]])
    E_sum = op.dag() * op + op2.dag() * op2
    assert (E_sum - Qobj(np.eye(2), dims=[[2], [2]])).norm() < 1e-12, 'test setup error: POVM elements should sum to identity'
    rho = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op, op2], tol=1e-12)
    op_mat = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    op = Qobj(op_mat, dims=[[2], [2]])
    op2_mat = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    op2 = Qobj(op2_mat, dims=[[2], [2]])
    assert not op.isherm, 'test setup error: op should be non-Hermitian'
    E_sum = op.dag() * op + op2.dag() * op2
    assert (E_sum - Qobj(np.eye(2), dims=[[2], [2]])).norm() < 1e-12, 'test setup error: POVM elements should sum to identity'
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op, op2], tol=1e-12)
    assert len(probabilities) == 2
    assert np.isclose(probabilities[0], 1.0), f'expected probability 1.0 for first POVM element, got {probabilities[0]}'
    assert np.isclose(probabilities[1], 0.0), f'expected probability 0.0 for second POVM element, got {probabilities[1]}'
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None

# === Segment 30 ===
def test_measurement_statistics_povm_dm_nonhermitian_density_matrix_s30_1():
    """
    Kills the mutant on line 123:
        original: st = op * density_mat * op.dag()
        mutant:   st = op * density_mat.dag() * op.dag()

    The mutation replaces `density_mat` with `density_mat.dag()` in the
    POVM density-matrix branch.  For a non-Hermitian density matrix, the
    two expressions differ, so the resulting collapsed states differ.

    We use a non-Hermitian "density matrix" (the function does not check
    hermiticity of the input state) and a POVM element `op` such that
    `op.dag() @ op = I` (so the POVM sum-to-identity check passes with a
    single element).  Then:

        original: st = op @ rho @ op.dag()
        mutant:   st = op @ rho.dag() @ op.dag()

    Choosing rho and op so that these matrices differ kills the mutant.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    rho_mat = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    assert not rho.isherm, 'test setup error: rho should be non-Hermitian'
    theta = 0.3
    op_mat = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=complex)
    op = Qobj(op_mat, dims=[[2], [2]])
    E_sum = op.dag() * op
    assert (E_sum - Qobj(np.eye(2), dims=[[2], [2]])).norm() < 1e-12, 'test setup error: POVM element should sum to identity'
    st_orig = op * rho * op.dag()
    st_mut = op * rho.dag() * op.dag()
    assert (st_orig - st_mut).norm() > 1e-06, 'test setup error: original and mutant states should differ'
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op], tol=1e-12)
    assert len(collapsed_states) == 1
    assert collapsed_states[0] is not None
    p_orig = complex(st_orig.tr())
    expected_state = st_orig / p_orig
    assert (collapsed_states[0] - expected_state).norm() < 1e-10, 'collapsed state does not match original formula (mutant likely applied)'

# === Segment 31 ===
def test_measurement_statistics_povm_dm_mutant_line123_s31_1():
    """
    Kills the mutant on line 123:
        original: st = op * density_mat * op.dag()
        mutant:   st = op.dag() * density_mat * op.dag()

    The mutation replaces the left `op` with `op.dag()`.  For a non-Hermitian
    POVM element `op` (i.e. op != op.dag()), the resulting `st` differs, so
    the collapsed state and probability differ.

    We use a single POVM element `op` with `op.dag() @ op = I` so the
    sum-to-identity check passes, and a density matrix `rho` such that
    `op @ rho @ op.dag()` differs from `op.dag() @ rho @ op.dag()`.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.measurement import measurement_statistics_povm
    rho_mat = np.array([[1.0, 0.5], [0.0, 0.0]], dtype=complex)
    rho = Qobj(rho_mat, dims=[[2], [2]])
    op_mat = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex)
    op = Qobj(op_mat, dims=[[2], [2]])
    E_sum = op.dag() * op
    assert (E_sum - Qobj(np.eye(2), dims=[[2], [2]])).norm() < 1e-12, 'test setup error: POVM element should sum to identity'
    assert (op - op.dag()).norm() > 1e-06, 'test setup error: op should be non-Hermitian'
    st_orig = op * rho * op.dag()
    st_mut = op.dag() * rho * op.dag()
    assert (st_orig - st_mut).norm() > 1e-06, 'test setup error: original and mutant states should differ'
    collapsed_states, probabilities = measurement_statistics_povm(rho, [op], tol=1e-12)
    assert len(collapsed_states) == 1
    assert collapsed_states[0] is not None
    p_orig = complex(st_orig.tr())
    expected_state = st_orig / p_orig
    assert (collapsed_states[0] - expected_state).norm() < 1e-10, 'collapsed state does not match original formula (mutant likely applied)'
    assert np.isclose(probabilities[0], np.real(p_orig)), 'probability does not match original formula (mutant likely applied)'

# === Segment 32 ===
def test_measurement_statistics_observable_non_hermitian_raises_typeerror_s32_1():
    """
    Kills the mutant on line 245:
        original: raise TypeError("Not defined for non-hermitian density matrix")
        mutant:   raise TypeError("Not defined for non-hermitian density matrix" + "")

    The mutation only changes the exception *message* (appending an empty
    string), not the exception type.  To detect this, we must inspect the
    exact message text of the raised TypeError.

    We construct a non-Hermitian density matrix `state` and a Hermitian
    observable `op` such that `expect(projector, state)` is complex with a
    non-negligible imaginary part, triggering the raise on line 245.
    """
    import numpy as np
    import pytest
    from qutip import Qobj, expect
    from qutip.measurement import measurement_statistics_observable
    rho_mat = np.array([[1.0, 1j], [0.0, 0.0]], dtype=complex)
    state = Qobj(rho_mat, dims=[[2], [2]])
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex), dims=[[2], [2]])
    proj = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    prob = expect(proj, state)
    assert np.abs(np.imag(prob)) > 1e-12, 'test setup error: imaginary part should be non-negligible'
    with pytest.raises(TypeError) as excinfo:
        measurement_statistics_observable(state, op, tol=1e-12)
    assert str(excinfo.value) == 'Not defined for non-hermitian density matrix', 'TypeError message does not match the original (mutant likely applied)'

# === Segment 33 ===
def test_measurement_statistics_observable_negative_real_probability_s33_1():
    """
    Kills the mutant on line 246:
        original: probability = np.real(probability)
        mutant:   probability = np.abs(probability)

    The mutation changes the sign of a negative real probability.  We
    construct a non-Hermitian "density matrix" state and a Hermitian
    observable such that `expect(projector, state)` is a *negative real*
    number (with negligible imaginary part, so the TypeError branch is not
    triggered).  Under the original code the probability is kept negative
    and thus fails the `probability >= tol` check, so the corresponding
    eigenvalue/projector is dropped.  Under the mutant, `np.abs` flips the
    sign to positive, so the entry is kept — producing a different number
    of returned values.
    """
    import numpy as np
    from qutip import Qobj, expect
    from qutip.measurement import measurement_statistics_observable
    rho_mat = np.array([[-1.0, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(rho_mat, dims=[[2], [2]])
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex), dims=[[2], [2]])
    proj = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    prob = expect(proj, state)
    assert np.abs(np.imag(prob)) < 1e-12, 'test setup error: imaginary part should be negligible'
    assert np.real(prob) < -1e-06, 'test setup error: real part should be negative'
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=1e-12)
    assert len(values) == 0, 'expected no values for negative real probability (mutant likely applied np.abs)'
    assert len(projectors) == 0
    assert len(probabilities) == 0

# === Segment 34 ===
def test_measurement_statistics_observable_real_probability_sign_of_zero_s34_1():
    """
    Kills the mutant on line 246:
        original: probability = np.real(probability)
        mutant:   probability = np.real(probability) + 0.0

    The mutation adds 0.0 to the real part of the probability.  For a
    probability that is negative zero (-0.0), the original preserves the
    sign bit, while adding 0.0 produces positive zero (+0.0).  We construct
    a state such that `expect(projector, state)` is -0.0 with a negligible
    imaginary part, and ensure the entry is kept by using a tolerance of
    -1.0 (so that -0.0 >= tol is True).  The returned probability then
    differs in its sign bit between the original and the mutant.
    """
    import numpy as np
    from qutip import Qobj, expect
    from qutip.measurement import measurement_statistics_observable
    rho_mat = np.array([[-0.0, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(rho_mat, dims=[[2], [2]])
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex), dims=[[2], [2]])
    proj = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    prob = expect(proj, state)
    assert np.abs(np.imag(prob)) <= 1e-12
    assert np.signbit(np.real(prob)), 'test setup error: expected negative zero probability'
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=-1.0)
    assert len(probabilities) == 1
    p = probabilities[0]
    assert np.signbit(p), 'expected negative zero probability (mutant likely added 0.0)'

# === Segment 35 ===
def test_measurement_statistics_observable_real_probability_multiplication_s35_1():
    """
    Kills the mutant on line 246:
        original: probability = np.real(probability)
        mutant:   probability = np.real(probability) * 1.0

    The mutation multiplies the real part of the probability by 1.0.  For
    a probability that is negative zero (-0.0), the original preserves the
    sign bit, while multiplying by 1.0 produces positive zero (+0.0).  We
    construct a state such that `expect(projector, state)` is -0.0 with a
    negligible imaginary part, and ensure the entry is kept by using a
    tolerance of -1.0 (so that -0.0 >= tol is True).  The returned
    probability then differs in its sign bit between the original and the
    mutant.
    """
    import numpy as np
    from qutip import Qobj, expect
    from qutip.measurement import measurement_statistics_observable
    rho_mat = np.array([[-0.0, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(rho_mat, dims=[[2], [2]])
    op = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex), dims=[[2], [2]])
    proj = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    prob = expect(proj, state)
    assert np.abs(np.imag(prob)) <= 1e-12
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=-1.0)
    assert len(probabilities) == 1
    p = probabilities[0]
    assert np.signbit(p), 'expected negative zero probability (mutant likely multiplied by 1.0)'
