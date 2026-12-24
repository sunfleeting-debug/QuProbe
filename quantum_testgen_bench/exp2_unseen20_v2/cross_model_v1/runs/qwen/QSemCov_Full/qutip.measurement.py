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

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _make_complex_povm_ops_d2():
    """
    Build a valid POVM {M0, M1} on d=2 with complex, non-Hermitian, non-symmetric ops.
    E0 = M0† M0 = diag(0.7, 0.3), E1 = M1† M1 = diag(0.3, 0.7), sum = I.
    M0 = diag(sqrt(0.7), sqrt(0.3)) * phase_diag_0
    M1 = diag(sqrt(0.3), sqrt(0.7)) * phase_diag_1
    """
    s0, s1 = (np.sqrt(0.7), np.sqrt(0.3))
    M0 = Qobj(np.array([[s0 * np.exp(0.3j), 0], [0, s1 * np.exp(1.1j)]]))
    M1 = Qobj(np.array([[s1 * np.exp(0.7j), 0], [0, s0 * np.exp(2.3j)]]))
    return [M0, M1]

def _make_complex_povm_ops_d2_offdiag():
    """
    Build a valid POVM on d=2 with complex, non-Hermitian, non-symmetric, off-diagonal ops.
    E0 = M0† M0, E1 = M1† M1, E0 + E1 = I.
    Use M0 = [[a, b], [c, d]] complex, then E0 = M0† M0.
    M1 = I - E0 (as sqrt via eigendecomposition).
    """
    M0_data = np.array([[0.8 + 0.1j, 0.2 - 0.3j], [0.1 + 0.4j, 0.5 - 0.2j]])
    M0 = Qobj(M0_data)
    E0 = M0.dag() * M0
    E1_data = np.eye(2, dtype=complex) - E0.full()
    eigvals, eigvecs = np.linalg.eigh(E1_data)
    eigvals = np.maximum(eigvals, 0)
    E1_data = eigvecs @ np.diag(eigvals) @ eigvecs.conj().T
    sqrt_eigvals = np.sqrt(eigvals)
    M1_data = eigvecs @ np.diag(sqrt_eigvals) @ eigvecs.conj().T
    M1 = Qobj(M1_data)
    return [M0, M1]

def _make_complex_density_matrix_d2():
    """Complex non-diagonal density matrix via [I2]."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _make_complex_statevector_d2():
    """Complex-phase statevector [I1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(2, 1))

def _make_complex_observable_d2():
    """Complex Hermitian observable (non-real, non-symmetric) on d=2."""
    rng = np.random.default_rng(123)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = B + B.conj().T
    return Qobj(H)

def test_qsc_r1_povm_dm_complex_op_dag_nontrivial_s3_1():
    """
    [AIC-COLLAPSED] L123: op.dag() in _measurement_statistics_povm_dm.
    Use complex non-Hermitian POVM ops on a complex density matrix so that
    op.dag() is genuinely different from op. Verify exact probabilities and
    collapsed states against first-principles NumPy computation [O1].
    """
    M0, M1 = _make_complex_povm_ops_d2()
    rho = _make_complex_density_matrix_d2()
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    M0_data = M0.full()
    M1_data = M1.full()
    rho_data = rho.full()
    E0 = M0_data.conj().T @ M0_data
    E1 = M1_data.conj().T @ M1_data
    p0_ref = np.real(np.trace(E0 @ rho_data))
    p1_ref = np.real(np.trace(E1 @ rho_data))
    np.testing.assert_allclose(p0_ref + p1_ref, 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_ref, rtol=1e-06, atol=1e-07)
    st0_ref = M0_data @ rho_data @ M0_data.conj().T / p0_ref
    st1_ref = M1_data @ rho_data @ M1_data.conj().T / p1_ref
    np.testing.assert_allclose(states[0].full(), st0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[1].full(), st1_ref, rtol=1e-06, atol=1e-07)
    M0_dag = M0.dag()
    assert not np.allclose(M0_dag.full(), M0_data), 'op.dag() should differ from op for complex non-Hermitian op'

def test_qsc_r1_povm_ket_complex_op_dag_nontrivial_s3_2():
    """
    [AIC-COLLAPSED] L179: op.dag() in measurement_statistics_povm.
    Use complex non-Hermitian POVM ops on a complex statevector.
    The function computes E = [op.dag() * op for op in ops].
    Verify exact probabilities and collapsed states [O1].
    """
    M0, M1 = _make_complex_povm_ops_d2()
    psi = _make_complex_statevector_d2()
    states, probs = measurement_statistics_povm(psi, [M0, M1])
    M0_data = M0.full()
    M1_data = M1.full()
    psi_data = psi.full()
    E0 = M0_data.conj().T @ M0_data
    E1 = M1_data.conj().T @ M1_data
    p0_ref = np.real(np.vdot(psi_data, E0 @ psi_data))
    p1_ref = np.real(np.vdot(psi_data, E1 @ psi_data))
    np.testing.assert_allclose(p0_ref + p1_ref, 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_ref, rtol=1e-06, atol=1e-07)
    collapsed0_ref = M0_data @ psi_data / np.sqrt(p0_ref)
    collapsed1_ref = M1_data @ psi_data / np.sqrt(p1_ref)
    np.testing.assert_allclose(states[0].full(), collapsed0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[1].full(), collapsed1_ref, rtol=1e-06, atol=1e-07)
    assert not np.allclose(M0.dag().full(), M0_data)

def test_qsc_r1_measurement_statistics_povm_ket_complex_s3_3():
    """
    Test measurement_statistics_povm with complex statevector and complex POVM ops.
    Verify probabilities sum to 1 and collapsed states are normalized.
    """
    M0, M1 = _make_complex_povm_ops_d2()
    psi = _make_complex_statevector_d2()
    states, probs = measurement_statistics_povm(psi, [M0, M1])
    assert len(states) == 2
    assert len(probs) == 2
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    for s in states:
        if s is not None:
            norm = np.vdot(s.full(), s.full()).real
            np.testing.assert_allclose(norm, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_povm_dm_complex_s3_4():
    """
    Test measurement_statistics_povm with complex density matrix and complex POVM ops.
    Verify probabilities sum to 1 and collapsed states are valid density matrices.
    """
    M0, M1 = _make_complex_povm_ops_d2()
    rho = _make_complex_density_matrix_d2()
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    assert len(states) == 2
    assert len(probs) == 2
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    for s in states:
        if s is not None:
            s_data = s.full()
            np.testing.assert_allclose(np.trace(s_data).real, 1.0, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(s_data, s_data.conj().T, rtol=1e-06, atol=1e-07)
            eigvals = np.linalg.eigvalsh(s_data)
            assert np.all(eigvals >= -1e-10)

def test_qsc_r1_measurement_statistics_povm_ket_ops_as_kets_s3_5():
    """
    Test measurement_statistics_povm when ops are passed as kets (L173-174 path).
    When all ops are kets, they are converted to op * op.dag().
    """
    v0 = np.array([np.sqrt(0.7) * np.exp(0.2j), np.sqrt(0.3) * np.exp(1.5j)])
    v1 = np.array([-np.sqrt(0.3) * np.exp(0.8j), np.sqrt(0.7) * np.exp(2.1j)])
    v0 = np.array([np.sqrt(0.7), np.sqrt(0.3) * np.exp(1j * 0.5)])
    v0 = v0 / np.linalg.norm(v0)
    v1 = np.array([-np.conj(v0[1]), np.conj(v0[0])])
    v1 = v1 / np.linalg.norm(v1)
    ket0 = Qobj(v0.reshape(2, 1))
    ket1 = Qobj(v1.reshape(2, 1))
    psi = _make_complex_statevector_d2()
    states, probs = measurement_statistics_povm(psi, [ket0, ket1])
    p0_ref = abs(np.vdot(v0, psi.full().flatten())) ** 2
    p1_ref = abs(np.vdot(v1, psi.full().flatten())) ** 2
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0] + probs[1], 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_measurement_statistics_observable_complex_s3_6():
    """
    Test measurement_statistics_observable with a complex Hermitian observable
    and complex statevector. Verify eigenvalues, projectors, and probabilities [O1].
    """
    H = _make_complex_observable_d2()
    psi = _make_complex_statevector_d2()
    values, projectors, probabilities = measurement_statistics_observable(psi, H)
    eigvals_ref, eigvecs_ref = np.linalg.eigh(H.full())
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for P in projectors:
        P_data = P.full()
        np.testing.assert_allclose(P_data @ P_data, P_data, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(P_data, P_data.conj().T, rtol=1e-06, atol=1e-07)
    for i, P in enumerate(projectors):
        p_ref = np.real(np.vdot(psi.full(), P.full() @ psi.full()))
        np.testing.assert_allclose(probabilities[i], p_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_complex_dm_s3_7():
    """
    Test measurement_statistics_observable with complex density matrix.
    """
    H = _make_complex_observable_d2()
    rho = _make_complex_density_matrix_d2()
    values, projectors, probabilities = measurement_statistics_observable(rho, H)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for i, P in enumerate(projectors):
        p_ref = np.real(np.trace(rho.full() @ P.full()))
        np.testing.assert_allclose(probabilities[i], p_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_complex_s3_8():
    """
    Test measure_observable with complex observable and statevector.
    Verify the returned eigenvalue is one of the observable's eigenvalues
    and the collapsed state is a valid normalized state.
    """
    H = _make_complex_observable_d2()
    psi = _make_complex_statevector_d2()
    np.random.seed(42)
    eigval, collapsed = measure_observable(psi, H)
    assert np.isreal(eigval) or abs(np.imag(eigval)) < 1e-10
    eigvals_ref = np.linalg.eigvalsh(H.full())
    min_dist = min((abs(eigval - ev) for ev in eigvals_ref))
    assert min_dist < 1e-10
    norm = np.vdot(collapsed.full(), collapsed.full()).real
    np.testing.assert_allclose(norm, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_complex_dm_s3_9():
    """
    Test measure_observable with complex density matrix.
    """
    H = _make_complex_observable_d2()
    rho = _make_complex_density_matrix_d2()
    np.random.seed(42)
    eigval, collapsed = measure_observable(rho, H)
    assert np.isreal(eigval) or abs(np.imag(eigval)) < 1e-10
    s_data = collapsed.full()
    np.testing.assert_allclose(np.trace(s_data).real, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s_data, s_data.conj().T, rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(s_data)
    assert np.all(eigvals >= -1e-10)

def test_qsc_r1_measure_povm_complex_s3_10():
    """
    Test measure_povm with complex POVM ops and complex statevector.
    Verify returned index is valid and collapsed state is normalized.
    """
    M0, M1 = _make_complex_povm_ops_d2()
    psi = _make_complex_statevector_d2()
    np.random.seed(42)
    index, state = measure_povm(psi, [M0, M1])
    assert index in [0, 1]
    norm = np.vdot(state.full(), state.full()).real
    np.testing.assert_allclose(norm, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_complex_dm_s3_11():
    """
    Test measure_povm with complex POVM ops and complex density matrix.
    """
    M0, M1 = _make_complex_povm_ops_d2()
    rho = _make_complex_density_matrix_d2()
    np.random.seed(42)
    index, state = measure_povm(rho, [M0, M1])
    assert index in [0, 1]
    s_data = state.full()
    np.testing.assert_allclose(np.trace(s_data).real, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s_data, s_data.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_dispatch_observable_s3_12():
    """
    Test measurement_statistics dispatches to measurement_statistics_observable
    when ops is a Qobj (observable).
    """
    H = _make_complex_observable_d2()
    psi = _make_complex_statevector_d2()
    values, projectors, probabilities = measurement_statistics(psi, H)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    values2, projectors2, probabilities2 = measurement_statistics_observable(psi, H)
    np.testing.assert_allclose(values, values2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probabilities, probabilities2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_measurement_statistics_dispatch_povm_s3_13():
    """
    Test measurement_statistics dispatches to measurement_statistics_povm
    when ops is a list.
    """
    M0, M1 = _make_complex_povm_ops_d2()
    psi = _make_complex_statevector_d2()
    states, probs = measurement_statistics(psi, [M0, M1])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    states2, probs2 = measurement_statistics_povm(psi, [M0, M1])
    np.testing.assert_allclose(probs, probs2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_measure_dispatch_observable_s3_14():
    """
    Test measure dispatches to measure_observable when ops is a Qobj.
    """
    H = _make_complex_observable_d2()
    psi = _make_complex_statevector_d2()
    np.random.seed(42)
    eigval, state = measure(psi, H)
    assert np.isreal(eigval) or abs(np.imag(eigval)) < 1e-10
    norm = np.vdot(state.full(), state.full()).real
    np.testing.assert_allclose(norm, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_dispatch_povm_s3_15():
    """
    Test measure dispatches to measure_povm when ops is a list.
    """
    M0, M1 = _make_complex_povm_ops_d2()
    psi = _make_complex_statevector_d2()
    np.random.seed(42)
    index, state = measure(psi, [M0, M1])
    assert index in [0, 1]
    norm = np.vdot(state.full(), state.full()).real
    np.testing.assert_allclose(norm, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_dm_zero_probability_branch_s3_16():
    """
    Test the zero-probability branch in _measurement_statistics_povm_dm (L133-135).
    Construct a POVM where one outcome has zero probability for a given state.
    """
    P0 = Qobj(np.array([[1.0, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0.0, 0], [0, 1.0]], dtype=complex))
    psi0 = np.array([np.exp(0.5j), 0.0], dtype=complex)
    psi0 = psi0 / np.linalg.norm(psi0)
    rho0 = ket2dm(Qobj(psi0.reshape(2, 1)))
    states, probs = measurement_statistics_povm(rho0, [P0, P1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-10)
    assert states[1] is None

def test_qsc_r1_povm_ket_zero_probability_branch_s3_17():
    """
    Test the zero-probability branch in _measurement_statistics_povm_ket (L80-82).
    """
    P0 = Qobj(np.array([[1.0, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0.0, 0], [0, 1.0]], dtype=complex))
    psi0 = np.array([np.exp(1.2j), 0.0], dtype=complex)
    psi0 = psi0 / np.linalg.norm(psi0)
    state = Qobj(psi0.reshape(2, 1))
    states, probs = measurement_statistics_povm(state, [P0, P1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-10)
    assert states[1] is None

def test_qsc_r1_povm_invalid_sum_not_identity_s3_18():
    """
    Test that measurement_statistics_povm raises ValueError when ops don't sum to identity.
    """
    M0 = Qobj(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    M1 = Qobj(np.array([[0.3, 0], [0, 0.3]], dtype=complex))
    psi = _make_complex_statevector_d2()
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(psi, [M0, M1])

def test_qsc_r1_povm_complex_3qubit_s3_19():
    """
    Test POVM measurement on a 3-qubit system (d=8) with complex ops.
    Uses a simple computational-basis POVM with complex phases.
    """
    d = 8
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q_mat, R_mat = np.linalg.qr(Z)
    phases = np.diag(R_mat) / np.abs(np.diag(R_mat))
    U = Q_mat * phases
    v0 = U[:, 0:1]
    P0 = v0 @ v0.conj().T
    P1 = np.eye(d) - P0
    op0 = Qobj(P0)
    op1 = Qobj(P1)
    psi_data = rng.normal(size=(d, 1)) + 1j * rng.normal(size=(d, 1))
    psi_data = psi_data / np.linalg.norm(psi_data)
    psi = Qobj(psi_data)
    states, probs = measurement_statistics_povm(psi, [op0, op1])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    p0_ref = np.real(np.vdot(psi_data, P0 @ psi_data))
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_degenerate_eigenvalues_s3_20():
    """
    Test measurement_statistics_observable with degenerate eigenvalues.
    The identity operator has all eigenvalues = 1 (degenerate).
    """
    I_op = qeye(2)
    psi = _make_complex_statevector_d2()
    values, projectors, probabilities = measurement_statistics_observable(psi, I_op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probabilities[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_deterministic_with_seed_s3_21():
    """
    Test that measure_observable is deterministic with fixed seed.
    """
    H = _make_complex_observable_d2()
    psi = _make_complex_statevector_d2()
    np.random.seed(42)
    eigval1, state1 = measure_observable(psi, H)
    np.random.seed(42)
    eigval2, state2 = measure_observable(psi, H)
    np.testing.assert_allclose(eigval1, eigval2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(state1.full(), state2.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_measure_povm_deterministic_with_seed_s3_22():
    """
    Test that measure_povm is deterministic with fixed seed.
    """
    M0, M1 = _make_complex_povm_ops_d2()
    psi = _make_complex_statevector_d2()
    np.random.seed(42)
    idx1, state1 = measure_povm(psi, [M0, M1])
    np.random.seed(42)
    idx2, state2 = measure_povm(psi, [M0, M1])
    assert idx1 == idx2
    np.testing.assert_allclose(state1.full(), state2.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_povm_ket_complex_collapsed_states_orthogonal_s3_23():
    """
    For a projective measurement (P0 + P1 = I, P0*P1 = 0),
    collapsed states from orthogonal outcomes should be orthogonal.
    """
    rng = np.random.default_rng(99)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q_mat, R_mat = np.linalg.qr(Z)
    phases = np.diag(R_mat) / np.abs(np.diag(R_mat))
    U = Q_mat * phases
    v0 = U[:, 0:1]
    v1 = U[:, 1:2]
    P0 = v0 @ v0.conj().T
    P1 = v1 @ v1.conj().T
    op0 = Qobj(P0)
    op1 = Qobj(P1)
    psi = _make_complex_statevector_d2()
    states, probs = measurement_statistics_povm(psi, [op0, op1])
    if probs[0] > 1e-10 and probs[1] > 1e-10:
        overlap = np.vdot(states[0].full(), states[1].full())
        np.testing.assert_allclose(abs(overlap), 0.0, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_values_match_eigenvalues_s3_24():
    """
    Verify that measurement_statistics_observable returns values that are
    actual eigenvalues of the observable [O1].
    """
    H = _make_complex_observable_d2()
    psi = _make_complex_statevector_d2()
    values, projectors, probabilities = measurement_statistics_observable(psi, H)
    eigvals_ref = np.linalg.eigvalsh(H.full())
    for v in values:
        min_dist = min((abs(v - ev) for ev in eigvals_ref))
        assert min_dist < 1e-10, f'Value {v} not close to any eigenvalue'

def test_qsc_r1_measure_observable_collapsed_state_is_eigenstate_s3_25():
    """
    After measuring an observable, the collapsed state should be an eigenstate
    of the projector corresponding to the measured eigenvalue.
    """
    H = _make_complex_observable_d2()
    psi = _make_complex_statevector_d2()
    np.random.seed(42)
    eigval, collapsed = measure_observable(psi, H)
    values, projectors, probabilities = measurement_statistics_observable(psi, H)
    for i, v in enumerate(values):
        if abs(v - eigval) < 1e-10:
            P = projectors[i]
            Pc = P.full() @ collapsed.full()
            np.testing.assert_allclose(Pc, collapsed.full(), rtol=1e-06, atol=1e-07)
            break
    else:
        pytest.fail('Measured eigenvalue not found among statistics values')

def test_qsc_r1_povm_complex_3outcomes_s3_26():
    """
    Test POVM with 3 complex outcomes on d=2.
    E0 + E1 + E2 = I, all PSD.
    """
    E0 = np.array([[0.5, 0], [0, 0]], dtype=complex)
    E1 = np.array([[0, 0], [0, 0.3]], dtype=complex)
    E2 = np.eye(2, dtype=complex) - E0 - E1
    M0 = Qobj(np.sqrt(E0))
    M1 = Qobj(np.sqrt(E1))
    M2 = Qobj(np.sqrt(E2))
    psi = _make_complex_statevector_d2()
    states, probs = measurement_statistics_povm(psi, [M0, M1, M2])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    psi_data = psi.full()
    p0_ref = np.real(np.vdot(psi_data, E0 @ psi_data))
    p1_ref = np.real(np.vdot(psi_data, E1 @ psi_data))
    p2_ref = np.real(np.vdot(psi_data, E2 @ psi_data))
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[2], p2_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_verify_input_type_errors_s3_27():
    """
    Test _verify_input error handling through public API.
    """
    psi = _make_complex_statevector_d2()
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, 'not_a_qobj')
    H = _make_complex_observable_d2()
    with pytest.raises(TypeError):
        measurement_statistics_observable('not_a_qobj', H)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, psi)
    op_3q = qeye(3)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, op_3q)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _make_complex_povm_ops_d2_s4():
    """
    Build a valid POVM {M0, M1} on d=2 with complex, non-Hermitian, non-symmetric ops.
    E0 = M0† M0 = diag(0.7, 0.3), E1 = M1† M1 = diag(0.3, 0.7), sum = I.
    M0 = diag(sqrt(0.7), sqrt(0.3)) * phase_diag_0
    M1 = diag(sqrt(0.3), sqrt(0.7)) * phase_diag_1
    """
    s0, s1 = (np.sqrt(0.7), np.sqrt(0.3))
    M0 = Qobj(np.array([[s0 * np.exp(0.3j), 0], [0, s1 * np.exp(1.1j)]]))
    M1 = Qobj(np.array([[s1 * np.exp(0.7j), 0], [0, s0 * np.exp(2.3j)]]))
    return [M0, M1]

def _make_complex_povm_ops_d2_offdiag_s4():
    """
    Build a valid POVM on d=2 with complex, non-Hermitian, non-symmetric,
    off-diagonal measurement operators.

    Construction: M0 = U @ diag(sqrt(e0)) where U is unitary (Hadamard-like
    with complex phases) and e0 = [0.7, 0.3].  Then E0 = M0† M0 = diag(e0)
    and E1 = I - E0 = diag(0.3, 0.7) is PSD, so M1 = sqrt(E1) is well-defined.
    """
    e0 = np.array([0.7, 0.3])
    sqrt_e0 = np.sqrt(e0)
    U_data = np.array([[1 / np.sqrt(2), 1j / np.sqrt(2)], [1j / np.sqrt(2), 1 / np.sqrt(2)]])
    M0_data = U_data @ np.diag(sqrt_e0)
    M0 = Qobj(M0_data)
    sqrt_e1 = np.sqrt(np.array([0.3, 0.7]))
    M1_data = np.diag(sqrt_e1)
    M1 = Qobj(M1_data)
    return [M0, M1]

def _make_complex_density_matrix_d2_s4():
    """Complex non-diagonal density matrix via [I2]."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _make_complex_statevector_d2_s4():
    """Complex-phase statevector [I1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(2, 1))

def _make_complex_observable_d2_s4():
    """Complex Hermitian observable (non-real, non-symmetric) on d=2."""
    rng = np.random.default_rng(123)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = B + B.conj().T
    return Qobj(H)

def test_qsc_r1_povm_ket_complex_op_dag_offdiag_s4_1():
    """
    [AIC-COLLAPSED] L179 with off-diagonal complex ops on ket.
    """
    M0, M1 = _make_complex_povm_ops_d2_offdiag_s4()
    psi = _make_complex_statevector_d2_s4()
    states, probs = measurement_statistics_povm(psi, [M0, M1])
    M0_data = M0.full()
    M1_data = M1.full()
    psi_data = psi.full()
    E0 = M0_data.conj().T @ M0_data
    E1 = M1_data.conj().T @ M1_data
    p0_ref = np.real(np.vdot(psi_data, E0 @ psi_data))
    p1_ref = np.real(np.vdot(psi_data, E1 @ psi_data))
    np.testing.assert_allclose(p0_ref + p1_ref, 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_ref, rtol=1e-06, atol=1e-07)
    collapsed0_ref = M0_data @ psi_data / np.sqrt(p0_ref)
    collapsed1_ref = M1_data @ psi_data / np.sqrt(p1_ref)
    np.testing.assert_allclose(states[0].full(), collapsed0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[1].full(), collapsed1_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_dm_complex_preserves_hermiticity_s4_2():
    """
    Verify that collapsed states from complex POVM on complex density matrix
    remain Hermitian and PSD [O1].
    """
    M0, M1 = _make_complex_povm_ops_d2_offdiag_s4()
    rho = _make_complex_density_matrix_d2_s4()
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    for s in states:
        if s is not None:
            s_data = s.full()
            np.testing.assert_allclose(s_data, s_data.conj().T, rtol=1e-06, atol=1e-07)
            eigvals = np.linalg.eigvalsh(s_data)
            assert np.all(eigvals >= -1e-10)
            np.testing.assert_allclose(np.trace(s_data).real, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_r2_observable_complex_dm_imaginary_raises_s5_1():
    """
    Lines 244-246: measurement_statistics_observable with a complex density matrix
    where expect(projector, rho) has non-negligible imaginary part -> TypeError.
    """
    rho_complex = Qobj(np.array([[0.5 + 0.1j, 0.2 + 0.3j], [0.1 - 0.05j, 0.5 - 0.1j]], dtype=complex), dims=[[2], [2]])
    op = sigmaz()
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(rho_complex, op)

def test_qsc_r2_observable_complex_dm_imaginary_within_tol_s5_2():
    """
    Lines 244-246: measurement_statistics_observable with a complex density matrix
    where expect(projector, rho) has negligible imaginary part -> takes np.real path.
    """
    rho_complex = Qobj(np.array([[0.5 + 1e-12j, 0.3 + 0.2j], [0.3 - 0.2j, 0.5 - 1e-12j]], dtype=complex), dims=[[2], [2]])
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(rho_complex, op)
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-06
    assert abs(values[0] - 1.0) < 1e-10 or abs(values[0] + 1.0) < 1e-10
    assert abs(values[1] - 1.0) < 1e-10 or abs(values[1] + 1.0) < 1e-10
    assert abs(abs(values[0]) - 1.0) < 1e-10
    assert abs(abs(values[1]) - 1.0) < 1e-10

def test_qsc_r2_observable_complex_dm_exact_probabilities_s5_3():
    """
    Lines 244-246: Verify exact probability values for complex DM with negligible
    imaginary parts, using first-principles NumPy reference [O1].
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    rho[0, 0] += 1e-13j
    rho[1, 1] += 1e-13j
    rho_qobj = Qobj(rho, dims=[[2], [2]])
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(rho_qobj, op)
    p_plus = 0.36
    p_minus = 0.64
    sorted_pairs = sorted(zip(values, probabilities))
    assert abs(sorted_pairs[0][0] - -1.0) < 1e-10
    assert abs(sorted_pairs[0][1] - p_minus) < 1e-06
    assert abs(sorted_pairs[1][0] - 1.0) < 1e-10
    assert abs(sorted_pairs[1][1] - p_plus) < 1e-06

def test_qsc_r2_povm_dm_complex_trace_imaginary_raises_s5_4():
    """
    Lines 126-128: _measurement_statistics_povm_dm with a non-Hermitian complex
    density matrix where tr(op * rho * op.dag()) has non-negligible imaginary part.
    """
    rho_complex = Qobj(np.array([[0.5 + 0.15j, 0.2 + 0.3j], [0.1 - 0.05j, 0.5 - 0.15j]], dtype=complex), dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(rho_complex, [P0, P1])

def test_qsc_r2_povm_dm_complex_trace_imaginary_within_tol_s5_5():
    """
    Lines 126-128: _measurement_statistics_povm_dm with complex DM where
    tr(op * rho * op.dag()) has negligible imaginary part -> takes np.real path.
    """
    rho_complex = Qobj(np.array([[0.5 + 1e-13j, 0.3 + 0.2j], [0.3 - 0.2j, 0.5 - 1e-13j]], dtype=complex), dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho_complex, [P0, P1])
    assert abs(probabilities[0] - 0.5) < 1e-06
    assert abs(probabilities[1] - 0.5) < 1e-06
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for st in collapsed_states:
        assert st is not None
        assert abs(st.tr() - 1.0) < 1e-06

def test_qsc_r2_observable_complex_dm_3d_exact_s5_6():
    """
    Lines 244-246: 3-dimensional complex DM with negligible imaginary parts,
    verifying exact eigenvalue grouping and probability computation [O1].
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    for i in range(3):
        rho[i, i] += 1e-13j
    rho_qobj = Qobj(rho, dims=[[3], [3]])
    obs = Qobj(np.diag([1.0, 2.0, 3.0]).astype(complex), dims=[[3], [3]])
    values, projectors, probabilities = measurement_statistics_observable(rho_qobj, obs)
    assert len(values) == 3
    assert len(probabilities) == 3
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for i, (val, prob) in enumerate(zip(values, probabilities)):
        expected_val = float(np.real(np.diag(obs.full())[i]))
        expected_prob = float(np.real(rho[i, i]))
        assert abs(val - expected_val) < 1e-06
        assert abs(prob - expected_prob) < 1e-06

def test_qsc_r2_povm_dm_3d_complex_exact_s5_7():
    """
    Lines 126-128: 3-dimensional complex DM with POVM, verifying exact
    probabilities and collapsed states [O1].
    """
    rng = np.random.default_rng(123)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    for i in range(3):
        rho[i, i] += 1e-13j
    rho_qobj = Qobj(rho, dims=[[3], [3]])
    P0 = Qobj(np.diag([1.0, 0.0, 0.0]).astype(complex), dims=[[3], [3]])
    P1 = Qobj(np.diag([0.0, 1.0, 0.0]).astype(complex), dims=[[3], [3]])
    P2 = Qobj(np.diag([0.0, 0.0, 1.0]).astype(complex), dims=[[3], [3]])
    collapsed_states, probabilities = measurement_statistics_povm(rho_qobj, [P0, P1, P2])
    assert abs(probabilities[0] - float(np.real(rho[0, 0]))) < 1e-06
    assert abs(probabilities[1] - float(np.real(rho[1, 1]))) < 1e-06
    assert abs(probabilities[2] - float(np.real(rho[2, 2]))) < 1e-06
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for i, st in enumerate(collapsed_states):
        assert st is not None
        assert abs(st.tr() - 1.0) < 1e-06
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, i] = 1.0
        np.testing.assert_allclose(st.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_complex_dm_large_imag_raises_s5_8():
    """
    Lines 244-246: Verify TypeError is raised with various magnitudes of
    imaginary parts in the density matrix.
    """
    rho = Qobj(np.array([[0.3 + 0.5j, 0.1 + 0.2j], [0.2 - 0.1j, 0.7 - 0.5j]], dtype=complex), dims=[[2], [2]])
    op = sigmaz()
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(rho, op)

def test_qsc_r2_povm_dm_large_imag_raises_s5_9():
    """
    Lines 126-128: Verify TypeError is raised with various magnitudes of
    imaginary parts in the density matrix for POVM DM path.
    """
    rho = Qobj(np.array([[0.3 + 0.4j, 0.2 + 0.1j], [0.1 - 0.2j, 0.7 - 0.4j]], dtype=complex), dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(rho, [P0, P1])

def test_qsc_r2_observable_complex_dm_boundary_tol_s5_10():
    """
    Lines 244-246: Test boundary behavior near tolerance threshold.
    With explicit tol parameter, verify the boundary between raising and not raising.
    """
    rho = Qobj(np.array([[0.5 + 0.01j, 0.3 + 0.1j], [0.3 - 0.1j, 0.5 - 0.01j]], dtype=complex), dims=[[2], [2]])
    op = sigmaz()
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(rho, op, tol=0.005)
    values, projectors, probabilities = measurement_statistics_observable(rho, op, tol=0.02)
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-06

def test_qsc_r2_povm_dm_boundary_tol_s5_11():
    """
    Lines 126-128: Test boundary behavior near tolerance threshold for POVM DM.
    """
    rho = Qobj(np.array([[0.5 + 0.01j, 0.3 + 0.1j], [0.3 - 0.1j, 0.5 - 0.01j]], dtype=complex), dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(rho, [P0, P1], tol=0.005)
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1], tol=0.02)
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-06

def test_qsc_r2_observable_complex_dm_differential_consistency_s5_12():
    """
    Lines 244-246: Differential cross-path consistency [O4]:
    Compare results from complex DM (with negligible imag) vs equivalent real DM.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho_real = np.outer(psi, psi.conj())
    rho_real_only = np.real(rho_real)
    rho_r = np.array([[0.64, 0.48], [0.48, 0.36]], dtype=float)
    rho_r_qobj = Qobj(rho_r, dims=[[2], [2]])
    rho_c = rho_r.astype(complex)
    rho_c[0, 0] += 1e-13j
    rho_c[1, 1] += 1e-13j
    rho_c_qobj = Qobj(rho_c, dims=[[2], [2]])
    op = sigmaz()
    vals_r, proj_r, probs_r = measurement_statistics_observable(rho_r_qobj, op)
    vals_c, proj_c, probs_c = measurement_statistics_observable(rho_c_qobj, op)
    np.testing.assert_allclose(vals_r, vals_c, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs_r, probs_c, rtol=1e-06, atol=1e-07)
    for pr, pc in zip(proj_r, proj_c):
        np.testing.assert_allclose(pr.full(), pc.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_dm_differential_consistency_s5_13():
    """
    Lines 126-128: Differential cross-path consistency [O4]:
    Compare results from complex DM (with negligible imag) vs equivalent real DM.
    """
    rho_r = np.array([[0.64, 0.48], [0.48, 0.36]], dtype=float)
    rho_r_qobj = Qobj(rho_r, dims=[[2], [2]])
    rho_c = rho_r.astype(complex)
    rho_c[0, 0] += 1e-13j
    rho_c[1, 1] += 1e-13j
    rho_c_qobj = Qobj(rho_c, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[2], [2]])
    states_r, probs_r = measurement_statistics_povm(rho_r_qobj, [P0, P1])
    states_c, probs_c = measurement_statistics_povm(rho_c_qobj, [P0, P1])
    np.testing.assert_allclose(probs_r, probs_c, rtol=1e-06, atol=1e-07)
    for sr, sc in zip(states_r, states_c):
        np.testing.assert_allclose(sr.full(), sc.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_complex_dm_4d_s5_14():
    """
    Lines 244-246: 4-dimensional complex DM with negligible imaginary parts,
    testing with a non-trivial observable [O1].
    """
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    for i in range(4):
        rho[i, i] += 1e-13j
    rho_qobj = Qobj(rho, dims=[[4], [4]])
    obs = Qobj(np.diag([1.0, 2.0, 3.0, 4.0]).astype(complex), dims=[[4], [4]])
    values, projectors, probabilities = measurement_statistics_observable(rho_qobj, obs)
    assert len(values) == 4
    assert len(probabilities) == 4
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for i in range(4):
        expected_prob = float(np.real(rho[i, i]))
        assert abs(probabilities[i] - expected_prob) < 1e-06
        assert abs(values[i] - float(np.diag(obs.full())[i])) < 1e-10

def test_qsc_r2_povm_dm_4d_complex_s5_15():
    """
    Lines 126-128: 4-dimensional complex DM with POVM elements,
    testing with non-trivial POVM [O1].
    """
    rng = np.random.default_rng(99)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    for i in range(4):
        rho[i, i] += 1e-13j
    rho_qobj = Qobj(rho, dims=[[4], [4]])
    ops = []
    for i in range(4):
        P = np.zeros((4, 4), dtype=complex)
        P[i, i] = 1.0
        ops.append(Qobj(P, dims=[[4], [4]]))
    collapsed_states, probabilities = measurement_statistics_povm(rho_qobj, ops)
    for i in range(4):
        expected_prob = float(np.real(rho[i, i]))
        assert abs(probabilities[i] - expected_prob) < 1e-06
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for i in range(4):
        assert collapsed_states[i] is not None
        assert abs(collapsed_states[i].tr() - 1.0) < 1e-06
        expected = np.zeros((4, 4), dtype=complex)
        expected[i, i] = 1.0
        np.testing.assert_allclose(collapsed_states[i].full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_complex_dm_nontrivial_observable_s5_16():
    """
    Lines 244-246: Complex DM with non-trivial (non-diagonal) observable,
    verifying eigenvalue grouping and probability computation [O1].
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    rho[0, 0] += 1e-13j
    rho[1, 1] += 1e-13j
    rho_qobj = Qobj(rho, dims=[[2], [2]])
    op = sigmax()
    values, projectors, probabilities = measurement_statistics_observable(rho_qobj, op)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)
    p_plus = abs(np.dot(plus.conj(), psi)) ** 2
    p_minus = abs(np.dot(minus.conj(), psi)) ** 2
    sorted_idx = np.argsort(values)
    assert abs(values[sorted_idx[0]] - -1.0) < 1e-10
    assert abs(values[sorted_idx[1]] - 1.0) < 1e-10
    assert abs(probabilities[sorted_idx[0]] - p_minus) < 1e-06
    assert abs(probabilities[sorted_idx[1]] - p_plus) < 1e-06
    assert abs(sum(probabilities) - 1.0) < 1e-06

def test_qsc_r2_povm_dm_complex_nontrivial_ops_s5_17():
    """
    Lines 126-128: Complex DM with non-trivial POVM elements (not just basis projectors)
    [O1].
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    rho[0, 0] += 1e-13j
    rho[1, 1] += 1e-13j
    rho_qobj = Qobj(rho, dims=[[2], [2]])
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)
    P_plus = Qobj(np.outer(plus, plus.conj()), dims=[[2], [2]])
    P_minus = Qobj(np.outer(minus, minus.conj()), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho_qobj, [P_plus, P_minus])
    p_plus_ref = abs(np.dot(plus.conj(), psi)) ** 2
    p_minus_ref = abs(np.dot(minus.conj(), psi)) ** 2
    assert abs(probabilities[0] - p_plus_ref) < 1e-06
    assert abs(probabilities[1] - p_minus_ref) < 1e-06
    assert abs(sum(probabilities) - 1.0) < 1e-06
    expected_st0 = np.outer(plus, plus.conj())
    np.testing.assert_allclose(collapsed_states[0].full(), expected_st0, rtol=1e-06, atol=1e-07)
    expected_st1 = np.outer(minus, minus.conj())
    np.testing.assert_allclose(collapsed_states[1].full(), expected_st1, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_r2_povm_dm_complex_exact_values_s6_1():
    """
    Lines 126-128: Verify exact probability values for complex DM with negligible
    imaginary parts using first-principles reference [O1].
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    rho[0, 0] += 1e-13j
    rho[1, 1] += 1e-13j
    rho_qobj = Qobj(rho, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho_qobj, [P0, P1])
    p0_ref = abs(psi[0]) ** 2
    p1_ref = abs(psi[1]) ** 2
    assert abs(probabilities[0] - p0_ref) < 1e-06
    assert abs(probabilities[1] - p1_ref) < 1e-06
    expected_st0 = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(collapsed_states[0].full(), expected_st0, rtol=1e-06, atol=1e-07)
    expected_st1 = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(collapsed_states[1].full(), expected_st1, rtol=1e-06, atol=1e-07)
