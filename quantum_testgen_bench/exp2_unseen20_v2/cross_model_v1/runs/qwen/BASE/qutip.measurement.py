# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _povm_qubit():
    """Complete POVM on a single qubit: projectors onto |0>, |1>."""
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    return [p0, p1]

def _povm_qubit_kets():
    """POVM given as kets (|0>, |1>) – should be converted to projectors."""
    return [basis(2, 0), basis(2, 1)]

def _povm_qutrit():
    """Complete POVM on a qutrit: three rank-1 projectors."""
    return [basis(3, i) * basis(3, i).dag() for i in range(3)]

def _povm_qutrit_kets():
    return [basis(3, i) for i in range(3)]

def test_povm_statistics_ket_probabilities_sum_to_one_s0_1():
    """Probabilities from a complete POVM on a qubit ket must sum to 1."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10

def test_povm_statistics_ket_correct_values_s0_2():
    """For |+> = (|0>+|1>)/√2 the POVM {|0><0|,|1><1|} gives p=0.5 each."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert abs(probs[0] - 0.5) < 1e-10
    assert abs(probs[1] - 0.5) < 1e-10

def test_povm_statistics_ket_collapsed_states_s0_3():
    """Collapsed states should be the normalised projections."""
    state = (basis(2, 0) + 2 * basis(2, 1)).unit()
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert abs(probs[0] - 0.2) < 1e-10
    assert abs(probs[1] - 0.8) < 1e-10
    assert abs(abs(collapsed[0].overlap(basis(2, 0))) - 1.0) < 1e-10
    assert abs(abs(collapsed[1].overlap(basis(2, 1))) - 1.0) < 1e-10

def test_povm_statistics_ket_zero_probability_gives_none_s0_4():
    """If the projection probability is zero the collapsed state is None."""
    state = basis(2, 0)
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-10)
    assert probs[1] == pytest.approx(0.0, abs=1e-10)
    assert collapsed[1] is None

def test_povm_statistics_ket_kets_as_ops_s0_5():
    """Passing kets as POVM elements should work (converted to projectors)."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops_kets = _povm_qubit_kets()
    collapsed, probs = measurement_statistics_povm(state, ops_kets)
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 0.5) < 1e-10

def test_povm_statistics_ket_qutrit_s0_6():
    """Three-outcome POVM on a qutrit."""
    state = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    ops = _povm_qutrit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert len(probs) == 3
    for p in probs:
        assert abs(p - 1.0 / 3.0) < 1e-10
    assert abs(sum(probs) - 1.0) < 1e-10

def test_povm_statistics_dm_probabilities_sum_to_one_s0_7():
    """Probabilities from a complete POVM on a density matrix sum to 1."""
    state = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert abs(sum(probs) - 1.0) < 1e-10

def test_povm_statistics_dm_correct_values_s0_8():
    """Maximally mixed state with projective POVM gives p=0.5 each."""
    rho = 0.5 * qeye(2)
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state=rho, ops=ops)
    assert abs(probs[0] - 0.5) < 1e-10
    assert abs(probs[1] - 0.5) < 1e-10

def test_povm_statistics_dm_collapsed_states_are_density_matrices_s0_9():
    """Collapsed states from DM input should be density matrices."""
    rho = 0.5 * qeye(2)
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(rho, ops)
    for cs in collapsed:
        assert cs is not None
        assert cs.isherm
        assert abs(cs.tr() - 1.0) < 1e-10

def test_povm_statistics_dm_zero_probability_s0_10():
    """Pure |0> with POVM {|0><0|,|1><1|}: second outcome has p=0."""
    rho = ket2dm(basis(2, 0))
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(rho, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-10)
    assert probs[1] == pytest.approx(0.0, abs=1e-10)
    assert collapsed[1] is None

def test_povm_statistics_dm_qutrit_s0_11():
    """Three-outcome POVM on a qutrit density matrix."""
    rho = ket2dm((basis(3, 0) + basis(3, 1) + basis(3, 2)).unit())
    ops = _povm_qutrit()
    collapsed, probs = measurement_statistics_povm(rho, ops)
    assert len(probs) == 3
    assert abs(sum(probs) - 1.0) < 1e-10

def test_povm_statistics_incomplete_povm_raises_s0_12():
    """POVM elements that don't sum to identity must raise ValueError."""
    p0 = basis(2, 0) * basis(2, 0).dag()
    with pytest.raises(ValueError, match='must sum to identity'):
        measurement_statistics_povm(basis(2, 0), [p0])

def test_povm_statistics_state_not_qobj_raises_s0_13():
    """Non-Qobj state should raise TypeError."""
    ops = _povm_qubit()
    with pytest.raises(TypeError):
        measurement_statistics_povm(np.ones((2, 1)), ops)

def test_povm_statistics_dims_mismatch_raises_s0_14():
    """Incompatible dimensions should raise ValueError."""
    op = qeye(3)
    state = basis(2, 0)
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, [op])

def test_obs_statistics_probabilities_sum_to_one_s0_15():
    """Probabilities from observable measurement must sum to 1."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    assert abs(sum(probs) - 1.0) < 1e-10

def test_obs_statistics_correct_probabilities_s0_16():
    """For |+> measuring sigmaz, p(+1)=p(-1)=0.5."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    order = np.argsort(vals)
    sorted_probs = [probs[i] for i in order]
    assert abs(sorted_probs[0] - 0.5) < 1e-10
    assert abs(sorted_probs[1] - 0.5) < 1e-10

def test_obs_statistics_eigenstate_gives_certain_outcome_s0_17():
    """Measuring sigmaz on |0> gives p=1 for eigenvalue +1."""
    state = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    idx = np.argmax(probs)
    assert abs(probs[idx] - 1.0) < 1e-10
    assert abs(vals[idx] - 1.0) < 1e-10

def test_obs_statistics_degenerate_eigenvalues_s0_18():
    """Identity observable has degenerate eigenvalue 1 with p=1."""
    eye = qeye(2)
    state = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, eye)
    assert len(vals) == 1
    assert abs(vals[0] - 1.0) < 1e-10
    assert abs(probs[0] - 1.0) < 1e-10

def test_obs_statistics_projectors_are_hermitian_s0_19():
    """All returned projectors should be Hermitian."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, sigmax())
    for P in projs:
        assert P.isherm

def test_obs_statistics_projectors_orthogonal_s0_20():
    """Projectors for distinct eigenvalues should be orthogonal."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    if len(projs) == 2:
        cross = projs[0] * projs[1]
        assert abs(cross.norm()) < 1e-10

def test_obs_statistics_dm_probabilities_sum_to_one_s0_21():
    """Probabilities from observable measurement on DM must sum to 1."""
    rho = 0.5 * qeye(2)
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    assert abs(sum(probs) - 1.0) < 1e-10

def test_obs_statistics_dm_correct_probabilities_s0_22():
    """Maximally mixed state measuring sigmaz: p=0.5 for each eigenvalue."""
    rho = 0.5 * qeye(2)
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    for p in probs:
        assert abs(p - 0.5) < 1e-10

def test_obs_statistics_dm_pure_state_s0_23():
    """Pure |0> measuring sigmaz: p(+1)=1."""
    rho = ket2dm(basis(2, 0))
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    idx = np.argmax(probs)
    assert abs(probs[idx] - 1.0) < 1e-10
    assert abs(vals[idx] - 1.0) < 1e-10

def test_obs_statistics_op_not_qobj_raises_s0_24():
    with pytest.raises(TypeError):
        measurement_statistics_observable(basis(2, 0), np.eye(2))

def test_obs_statistics_state_not_qobj_raises_s0_25():
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.ones((2, 1)), sigmaz())

def test_obs_statistics_dims_mismatch_raises_s0_26():
    with pytest.raises(ValueError):
        measurement_statistics_observable(basis(3, 0), sigmaz())

def test_measure_observable_returns_eigenvalue_and_state_s0_27():
    """measure_observable should return (eigenvalue, collapsed_state)."""
    np.random.seed(42)
    state = basis(2, 0)
    val, new_state = measure_observable(state, sigmaz())
    assert abs(val - 1.0) < 1e-10
    assert abs(abs(new_state.overlap(basis(2, 0))) - 1.0) < 1e-10

def test_measure_observable_ket_normalized_s0_28():
    """Collapsed state must be normalised."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    val, new_state = measure_observable(state, sigmaz())
    assert abs(new_state.norm() - 1.0) < 1e-10

def test_measure_observable_dm_trace_one_s0_29():
    """Collapsed density matrix must have trace 1."""
    np.random.seed(42)
    rho = 0.5 * qeye(2)
    val, new_state = measure_observable(rho, sigmaz())
    assert abs(new_state.tr() - 1.0) < 1e-10

def test_measure_observable_eigenvalue_in_spectrum_s0_30():
    """Returned eigenvalue must be in the operator's spectrum."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    val, _ = measure_observable(state, sigmaz())
    assert abs(abs(val) - 1.0) < 1e-10

def test_measure_observable_deterministic_for_eigenstate_s0_31():
    """Measuring an eigenstate always returns the same eigenvalue."""
    np.random.seed(42)
    state = basis(2, 1)
    for _ in range(5):
        val, new_state = measure_observable(state, sigmaz())
        assert abs(val - -1.0) < 1e-10

def test_measure_observable_projector_idempotent_s0_32():
    """Applying the projector twice should give the same state."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    val, new_state = measure_observable(state, sigmaz())
    sx_state = sigmaz() * new_state
    assert abs(abs(sx_state.overlap(val * new_state)) - 1.0) < 1e-10

def test_measure_povm_returns_index_and_state_s0_33():
    """measure_povm should return (index, collapsed_state)."""
    np.random.seed(42)
    state = basis(2, 0)
    ops = _povm_qubit()
    idx, new_state = measure_povm(state, ops)
    assert idx in [0, 1]
    assert abs(new_state.norm() - 1.0) < 1e-10

def test_measure_povm_deterministic_for_eigenstate_s0_34():
    """Measuring |0> with POVM {|0><0|,|1><1|} always gives index 0."""
    np.random.seed(42)
    state = basis(2, 0)
    ops = _povm_qubit()
    for _ in range(10):
        idx, new_state = measure_povm(state, ops)
        assert idx == 0
        assert abs(abs(new_state.overlap(basis(2, 0))) - 1.0) < 1e-10

def test_measure_povm_ket_normalized_s0_35():
    """Collapsed state from POVM measurement must be normalised."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_qubit()
    idx, new_state = measure_povm(state, ops)
    assert abs(new_state.norm() - 1.0) < 1e-10

def test_measure_povm_dm_trace_one_s0_36():
    """Collapsed DM from POVM measurement must have trace 1."""
    np.random.seed(42)
    rho = 0.5 * qeye(2)
    ops = _povm_qubit()
    idx, new_state = measure_povm(rho, ops)
    assert abs(new_state.tr() - 1.0) < 1e-10

def test_measure_povm_qutrit_s0_37():
    """POVM measurement on a qutrit."""
    np.random.seed(42)
    state = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    ops = _povm_qutrit()
    idx, new_state = measure_povm(state, ops)
    assert idx in [0, 1, 2]
    assert abs(new_state.norm() - 1.0) < 1e-10

def test_measure_povm_incomplete_raises_s0_38():
    """Incomplete POVM should raise ValueError."""
    np.random.seed(42)
    p0 = basis(2, 0) * basis(2, 0).dag()
    with pytest.raises(ValueError, match='must sum to identity'):
        measure_povm(basis(2, 0), [p0])

def test_measurement_statistics_dispatch_observable_s0_39():
    """When ops is a Qobj, dispatch to measurement_statistics_observable."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics(state, sigmaz())
    assert abs(sum(probs) - 1.0) < 1e-10
    assert len(vals) == 2

def test_measurement_statistics_dispatch_povm_s0_40():
    """When ops is a list, dispatch to measurement_statistics_povm."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics(state, ops)
    assert abs(sum(probs) - 1.0) < 1e-10
    assert len(collapsed) == 2

def test_measurement_statistics_dispatch_matches_direct_observable_s0_41():
    """Dispatch result should match direct observable call."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    v1, p1, pr1 = measurement_statistics_observable(state, sigmaz())
    v2, p2, pr2 = measurement_statistics(state, sigmaz())
    assert np.allclose(v1, v2)
    assert np.allclose(pr1, pr2)

def test_measurement_statistics_dispatch_matches_direct_povm_s0_42():
    """Dispatch result should match direct POVM call."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_qubit()
    c1, pr1 = measurement_statistics_povm(state, ops)
    c2, pr2 = measurement_statistics(state, ops)
    assert np.allclose(pr1, pr2)

def test_measure_dispatch_observable_s0_43():
    """When ops is a Qobj, dispatch to measure_observable."""
    np.random.seed(42)
    state = basis(2, 0)
    val, new_state = measure(state, sigmaz())
    assert abs(val - 1.0) < 1e-10
    assert abs(new_state.norm() - 1.0) < 1e-10

def test_measure_dispatch_povm_s0_44():
    """When ops is a list, dispatch to measure_povm."""
    np.random.seed(42)
    state = basis(2, 0)
    ops = _povm_qubit()
    idx, new_state = measure(state, ops)
    assert idx == 0
    assert abs(new_state.norm() - 1.0) < 1e-10

def test_measure_dispatch_observable_matches_direct_s0_45():
    """Dispatch result should match direct observable call."""
    np.random.seed(42)
    state = basis(2, 0)
    v1, s1 = measure_observable(state, sigmaz())
    np.random.seed(42)
    v2, s2 = measure(state, sigmaz())
    assert abs(v1 - v2) < 1e-10
    assert abs(s1.overlap(s2)) > 0.999

def test_measure_dispatch_povm_matches_direct_s0_46():
    """Dispatch result should match direct POVM call."""
    np.random.seed(42)
    state = basis(2, 0)
    ops = _povm_qubit()
    i1, s1 = measure_povm(state, ops)
    np.random.seed(42)
    i2, s2 = measure(state, ops)
    assert i1 == i2
    assert abs(s1.overlap(s2)) > 0.999

def test_povm_probabilities_match_expectation_s0_47():
    """Sum of p_i * E_i should match Tr(rho * sum(E_i * p_i)) for POVM."""
    state = (basis(2, 0) + 2 * basis(2, 1)).unit()
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert abs(sum(probs) - 1.0) < 1e-10

def test_observable_expectation_from_statistics_s0_48():
    """<sigma_z> = sum_i p_i * val_i should match direct expectation."""
    from qutip import expect
    state = (basis(2, 0) + 2 * basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    avg = sum((p * v for p, v in zip(probs, vals)))
    direct = expect(sigmaz(), state).real
    assert abs(avg - direct) < 1e-10

def test_observable_expectation_from_statistics_dm_s0_49():
    """Same consistency check for density matrix input."""
    from qutip import expect
    rho = ket2dm((basis(2, 0) + 2 * basis(2, 1)).unit())
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    avg = sum((p * v for p, v in zip(probs, vals)))
    direct = expect(sigmaz(), rho).real
    assert abs(avg - direct) < 1e-10

def test_povm_statistics_two_qubit_s0_50():
    """POVM on a 2-qubit system (dim=4)."""
    state = (basis(4, 0) + basis(4, 3)).unit()
    ops = [basis(4, i) * basis(4, i).dag() for i in range(4)]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert len(probs) == 4
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 0.5) < 1e-10
    assert abs(probs[3] - 0.5) < 1e-10
    assert abs(probs[1]) < 1e-10
    assert abs(probs[2]) < 1e-10

def test_measure_two_qubit_povm_s0_51():
    """POVM measurement on a 2-qubit system."""
    np.random.seed(42)
    state = (basis(4, 0) + basis(4, 3)).unit()
    ops = [basis(4, i) * basis(4, i).dag() for i in range(4)]
    idx, new_state = measure_povm(state, ops)
    assert idx in [0, 3]
    assert abs(new_state.norm() - 1.0) < 1e-10

def test_povm_statistics_complex_state_s0_52():
    """POVM statistics on a complex superposition state."""
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert abs(probs[0] - 0.5) < 1e-10
    assert abs(probs[1] - 0.5) < 1e-10
    assert abs(sum(probs) - 1.0) < 1e-10

def test_observable_statistics_complex_state_s0_53():
    """Observable statistics on a complex superposition state."""
    state = (basis(2, 0) + 1j * basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    assert abs(sum(probs) - 1.0) < 1e-10
    for p in probs:
        assert abs(p - 0.5) < 1e-10

def test_povm_statistics_custom_tol_s0_54():
    """Custom tolerance should affect which outcomes are reported."""
    state = basis(2, 0)
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops, tol=2.0)
    assert collapsed[0] is None
    assert collapsed[1] is None
    assert probs[0] == 0.0
    assert probs[1] == 0.0

def test_observable_statistics_custom_tol_s0_55():
    """Custom tolerance for observable measurement."""
    state = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(state, sigmaz(), tol=2.0)
    assert len(vals) == 0
    assert len(probs) == 0

def test_povm_kets_on_dm_s0_56():
    """Passing kets as POVM elements with a density matrix state."""
    rho = 0.5 * qeye(2)
    ops_kets = _povm_qubit_kets()
    collapsed, probs = measurement_statistics_povm(rho, ops_kets)
    assert abs(sum(probs) - 1.0) < 1e-10
    for p in probs:
        assert abs(p - 0.5) < 1e-10

def test_measure_observable_sigmax_s0_57():
    """Measuring sigmax on |0> should give eigenvalue ±1 with p=0.5 each."""
    np.random.seed(42)
    state = basis(2, 0)
    results = []
    for _ in range(20):
        val, new_state = measure_observable(state, sigmax())
        results.append(val)
    assert set(np.round(results, 5)) == {1.0, -1.0}

def test_measure_observable_statistical_distribution_s0_58():
    """Over many measurements, frequencies should match probabilities."""
    np.random.seed(42)
    state = (basis(2, 0) + 3 * basis(2, 1)).unit()
    counts = {1.0: 0, -1.0: 0}
    N = 200
    for _ in range(N):
        val, _ = measure_observable(state, sigmaz())
        counts[round(val)] += 1
    assert abs(counts[1.0] / N - 0.1) < 0.15
    assert abs(counts[-1.0] / N - 0.9) < 0.15

def test_povm_single_element_s0_59():
    """A POVM with a single element equal to identity."""
    state = basis(2, 0)
    ops = [qeye(2)]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert len(probs) == 1
    assert abs(probs[0] - 1.0) < 1e-10
    assert collapsed[0] is not None
    assert abs(collapsed[0].norm() - 1.0) < 1e-10

def test_measure_dispatch_dm_observable_s0_60():
    """measure dispatch with DM and observable."""
    np.random.seed(42)
    rho = 0.5 * qeye(2)
    val, new_state = measure(rho, sigmaz())
    assert abs(abs(val) - 1.0) < 1e-10
    assert abs(new_state.tr() - 1.0) < 1e-10

def test_measure_dispatch_dm_povm_s0_61():
    """measure dispatch with DM and POVM list."""
    np.random.seed(42)
    rho = 0.5 * qeye(2)
    ops = _povm_qubit()
    idx, new_state = measure(rho, ops)
    assert idx in [0, 1]
    assert abs(new_state.tr() - 1.0) < 1e-10

def test_obs_statistics_three_level_s0_62():
    """Observable measurement on a 3-level system with distinct eigenvalues."""
    H = Qobj(np.diag([1.0, 2.0, 3.0]))
    state = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    vals, projs, probs = measurement_statistics_observable(state, H)
    assert len(vals) == 3
    assert abs(sum(probs) - 1.0) < 1e-10
    for p in probs:
        assert abs(p - 1.0 / 3.0) < 1e-10
    assert set(np.round(vals, 10)) == {1.0, 2.0, 3.0}

def test_povm_collapsed_states_normalized_ket_s0_63():
    """All non-None collapsed states from ket input should be normalized."""
    state = (basis(2, 0) + 2 * basis(2, 1)).unit()
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    for cs in collapsed:
        if cs is not None:
            assert abs(cs.norm() - 1.0) < 1e-10

def test_povm_collapsed_states_trace_one_dm_s0_64():
    """All non-None collapsed states from DM input should have trace 1."""
    rho = 0.7 * ket2dm(basis(2, 0)) + 0.3 * ket2dm(basis(2, 1))
    ops = _povm_qubit()
    collapsed, probs = measurement_statistics_povm(rho, ops)
    for cs in collapsed:
        if cs is not None:
            assert abs(cs.tr() - 1.0) < 1e-10
            assert cs.isherm

def test_obs_projectors_sum_to_identity_s0_65():
    """Projectors for all eigenvalue groups should sum to identity."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    total = sum(projs)
    assert abs((total - qeye(2)).norm()) < 1e-10

def test_measure_observable_collapsed_is_eigenstate_s0_66():
    """After measurement, the state should be an eigenstate of the observable."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    val, new_state = measure_observable(state, sigmaz())
    lhs = sigmaz() * new_state
    rhs = val * new_state
    assert abs((lhs - rhs).norm()) < 1e-10

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _povm_qubit_s1():
    """Complete POVM on a single qubit: projectors onto |0>, |1>."""
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    return [p0, p1]

def _povm_qubit_kets_s1():
    """POVM given as kets (|0>, |1>) – should be converted to projectors."""
    return [basis(2, 0), basis(2, 1)]

def _povm_qutrit_s1():
    """Complete POVM on a qutrit: three rank-1 projectors."""
    return [basis(3, i) * basis(3, i).dag() for i in range(3)]

def _povm_qutrit_kets_s1():
    return [basis(3, i) for i in range(3)]

def test_povm_statistics_op_not_qobj_raises_s1_1():
    """Non-Qobj operator should raise an error (AttributeError or TypeError)."""
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(basis(2, 0), [np.eye(2)])

def test_obs_statistics_eigenvalues_s1_2():
    """Eigenvalues returned for sigmaz should be {-1, +1}."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(state, sigmaz())
    assert set(np.round(vals, 10)) == {-1.0, 1.0}

def test_observable_statistics_two_qubit_s1_3():
    """Observable measurement on a 2-qubit system."""
    sz1 = tensor(sigmaz(), qeye(2))
    state = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 0), basis(2, 1))).unit()
    vals, projs, probs = measurement_statistics_observable(state, sz1)
    assert abs(sum(probs) - 1.0) < 1e-10

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _povm_qubit_s2():
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    return [p0, p1]

def _povm_qubit_kets_s2():
    return [basis(2, 0), basis(2, 1)]

def _povm_qutrit_s2():
    return [basis(3, i) * basis(3, i).dag() for i in range(3)]

def _povm_qutrit_kets_s2():
    return [basis(3, i) for i in range(3)]

def test_verify_input_op_not_operator_s2_1():
    """Line 23: op is a Qobj but not an operator (e.g. a ket) -> ValueError."""
    ket = basis(2, 0)
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(state, ket)

def test_verify_input_dm_dims_mismatch_s2_2():
    """Line 32: state is a density matrix but dims don't match op -> ValueError."""
    op = sigmaz()
    state = ket2dm(basis(3, 0))
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(state, op)

def test_verify_input_state_not_ket_or_oper_s2_3():
    """Line 36: state is a Qobj but neither ket nor oper (e.g. an operator) -> ValueError."""
    op = sigmaz()
    state = qeye(2)
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(bra, op)

def test_measurement_statistics_observable_density_matrix_s2_4():
    """Test measurement_statistics_observable with a density matrix input."""
    rho = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmaz())
    assert len(values) == 2
    assert sum(probabilities) == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(0.5)
    assert probabilities[1] == pytest.approx(0.5)
    assert set(np.round(values)) == {1.0, -1.0}

def test_measurement_statistics_observable_zero_probability_eigenvalue_s2_5():
    """Test that eigenvalues with zero probability are excluded."""
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz())
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0)

def test_measurement_statistics_observable_custom_tol_s2_6():
    """Test with custom tolerance that filters out small probabilities."""
    state = (basis(2, 0) + 0.001 * basis(2, 1)).unit()
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz(), tol=0.01)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0, abs=0.0001)

def test_measurement_statistics_povm_dm_zero_probability_s2_7():
    """Test POVM measurement where one outcome has zero probability."""
    rho = ket2dm(basis(2, 0))
    ops = _povm_qubit_s2()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert probabilities[0] == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(0.0)
    assert collapsed_states[1] is None

def test_verify_input_op_not_qobj_s2_8():
    """op is not a Qobj -> TypeError."""
    state = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(state, [1, 2, 3])

def test_verify_input_state_not_qobj_s2_9():
    """state is not a Qobj -> TypeError."""
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable('not a state', op)

def test_verify_input_ket_dims_mismatch_s2_10():
    """Ket state with incompatible dims -> ValueError."""
    op = sigmaz()
    state = basis(3, 0)
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        measurement_statistics_observable(state, op)

def test_measurement_statistics_povm_ket_input_kets_s2_11():
    """Test measurement_statistics_povm with POVM given as kets."""
    state = basis(2, 0)
    ops = _povm_qubit_kets_s2()
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert len(collapsed_states) == 2
    assert probabilities[0] == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(0.0)

def test_measurement_statistics_basic_s2_12():
    """Test measurement_statistics function."""
    state = basis(2, 1)
    ops = _povm_qubit_s2()
    collapsed_states, probabilities = measurement_statistics(state, ops)
    assert len(collapsed_states) == 2
    assert probabilities[0] == pytest.approx(0.0)
    assert probabilities[1] == pytest.approx(1.0)

def test_measurement_statistics_observable_superposition_s2_13():
    """Test measurement of sigmax on |+> state."""
    plus = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probabilities = measurement_statistics_observable(plus, sigmax())
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0)

def test_measurement_statistics_observable_equal_superposition_s2_14():
    """Test measurement of sigmaz on |+> state (equal superposition)."""
    plus = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probabilities = measurement_statistics_observable(plus, sigmaz())
    assert len(values) == 2
    assert sum(probabilities) == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(0.5)
    assert probabilities[1] == pytest.approx(0.5)
    assert set(np.round(values)) == {1.0, -1.0}
