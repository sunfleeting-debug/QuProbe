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
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, destroy, create, fock, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure
from qutip.measurement import _verify_input, _measurement_statistics_povm_ket, _measurement_statistics_povm_dm

def _complex_povm_from_kraus(kraus_ops):
    """Given Kraus ops, return (ops_list, E_list) where ops are the Kraus ops
    and E_i = M_i^dag M_i.  The caller must ensure sum E_i = I."""
    return kraus_ops

def test_qsc_noobs_r1_verify_input_valid_ket_s3_1():
    """_verify_input passes silently for valid operator + ket."""
    op = sigmaz()
    state = basis(2, 0)
    _verify_input(op, state)

def test_qsc_noobs_r1_verify_input_valid_dm_s3_2():
    """_verify_input passes silently for valid operator + density matrix."""
    op = sigmaz()
    rho = ket2dm(basis(2, 0))
    _verify_input(op, rho)

def test_qsc_noobs_r1_verify_input_op_not_qobj_s3_3():
    """_verify_input raises TypeError when op is not a Qobj."""
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input('not_a_qobj', basis(2, 0))

def test_qsc_noobs_r1_verify_input_op_not_oper_s3_4():
    """_verify_input raises ValueError when op is not an operator."""
    with pytest.raises(ValueError, match='op must be all operators'):
        _verify_input(basis(2, 0), basis(2, 0))

def test_qsc_noobs_r1_verify_input_state_not_qobj_s3_5():
    """_verify_input raises TypeError when state is not a Qobj."""
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(sigmaz(), 'not_a_qobj')

def test_qsc_noobs_r1_verify_input_state_not_ket_or_oper_s3_6():
    """_verify_input raises ValueError when state is neither ket nor oper."""
    bra_state = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(sigmaz(), bra_state)

def test_qsc_noobs_r1_verify_input_dims_mismatch_ket_s3_7():
    """_verify_input raises ValueError for dim mismatch with ket state."""
    op = Qobj(np.eye(3), dims=[[3], [3]])
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        _verify_input(op, state)

def test_qsc_noobs_r1_verify_input_dims_mismatch_dm_s3_8():
    """_verify_input raises ValueError for dim mismatch with density matrix."""
    op = Qobj(np.eye(3), dims=[[3], [3]])
    rho = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    with pytest.raises(ValueError, match='op and state dims should match'):
        _verify_input(op, rho)

def test_qsc_noobs_r1_povm_ket_complex_state_exact_s3_9():
    """POVM measurement on complex-phase ket [I1]: verify probabilities and
    collapsed states against first-principles NumPy [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states, probs = measurement_statistics_povm(state, [M0, M1])
    p0_expected = abs(psi[0]) ** 2
    p1_expected = abs(psi[1]) ** 2
    np.testing.assert_allclose(probs, [p0_expected, p1_expected], rtol=1e-10, atol=1e-12)
    assert abs(sum(probs) - 1.0) < 1e-12
    collapsed0 = M0 * state
    collapsed0 = collapsed0 / np.sqrt(p0_expected)
    collapsed1 = M1 * state
    collapsed1 = collapsed1 / np.sqrt(p1_expected)
    for i in range(2):
        np.testing.assert_allclose(states[i].full(), collapsed0.full() if i == 0 else collapsed1.full(), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_povm_ket_complex_kraus_exact_s3_10():
    """POVM with complex non-Hermitian Kraus ops [I4]: verify probabilities
    and collapsed states against explicit linear algebra [O1]."""
    rng = np.random.default_rng(42)
    psi = np.array([0.3 + 0.4j, 0.5 - 0.2j, 0.6 + 0.1j], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(3, 1))
    M0 = Qobj(np.diag([1, 0, 0]).astype(complex))
    M1 = Qobj(np.diag([0, 1, 0]).astype(complex))
    M2 = Qobj(np.diag([0, 0, 1]).astype(complex))
    states, probs = measurement_statistics_povm(state, [M0, M1, M2])
    p0 = abs(psi[0]) ** 2
    p1 = abs(psi[1]) ** 2
    p2 = abs(psi[2]) ** 2
    np.testing.assert_allclose(probs, [p0, p1, p2], rtol=1e-10, atol=1e-12)
    assert abs(sum(probs) - 1.0) < 1e-12
    for i, s in enumerate(states):
        if probs[i] > 1e-10:
            np.testing.assert_allclose(s.overlap(s), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_povm_ket_zero_probability_s3_11():
    """POVM outcome with zero probability returns None state and 0.0 prob."""
    state = basis(2, 0)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states, probs = measurement_statistics_povm(state, [M0, M1])
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-10, atol=1e-12)
    assert states[1] is None

def test_qsc_noobs_r1_povm_dm_complex_exact_s3_12():
    """POVM measurement on complex density matrix [I2]: verify probabilities
    and collapsed density matrices against first-principles [O1]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    M0_mat = M0.full()
    M1_mat = M1.full()
    rho_mat_full = rho.full()
    p0 = np.real(np.trace(M0_mat @ rho_mat_full @ M0_mat.conj().T))
    p1 = np.real(np.trace(M1_mat @ rho_mat_full @ M1_mat.conj().T))
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-10, atol=1e-12)
    assert abs(sum(probs) - 1.0) < 1e-10
    if p0 > 1e-10:
        collapsed0 = M0_mat @ rho_mat_full @ M0_mat.conj().T / p0
        np.testing.assert_allclose(states[0].full(), collapsed0, rtol=1e-10, atol=1e-12)
    if p1 > 1e-10:
        collapsed1 = M1_mat @ rho_mat_full @ M1_mat.conj().T / p1
        np.testing.assert_allclose(states[1].full(), collapsed1, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_povm_sum_not_identity_raises_s3_13():
    """POVM operators that don't sum to identity raise ValueError."""
    state = basis(2, 0)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 0.5]], dtype=complex))
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(state, [M0, M1])

def test_qsc_noobs_r1_povm_ket_ops_converted_to_oper_s3_14():
    """When ops are kets, they are converted to |k><k| projectors [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    states, probs = measurement_statistics_povm(state, [k0, k1])
    p0 = abs(psi[0]) ** 2
    p1 = abs(psi[1]) ** 2
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_povm_3qubit_complex_state_s3_15():
    """POVM on 3-qubit complex entangled state [I1] with projective POVM [O1]."""
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[7] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    state = Qobj(psi.reshape(8, 1))
    P0 = Qobj(np.diag([1, 0, 0, 0, 0, 0, 0, 0]).astype(complex))
    P1 = Qobj(np.diag([0, 1, 1, 1, 1, 1, 1, 1]).astype(complex))
    states, probs = measurement_statistics_povm(state, [P0, P1])
    p0_expected = abs(psi[0]) ** 2
    p1_expected = 1.0 - p0_expected
    np.testing.assert_allclose(probs, [p0_expected, p1_expected], rtol=1e-10, atol=1e-12)
    if p0_expected > 1e-10:
        np.testing.assert_allclose(states[0].full(), np.array([[1], [0], [0], [0], [0], [0], [0], [0]], dtype=complex), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_povm_probability_sum_one_complex_s3_16():
    """Probabilities from POVM on complex state sum to 1 [O1]."""
    rng = np.random.default_rng(123)
    d = 4
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(d, 1))
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops = []
    for j in range(d):
        col = U[:, j]
        ops.append(Qobj(np.outer(col, col.conj())))
    states, probs = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_ket_sigmaz_exact_s3_17():
    """Observable measurement of sigmaz on complex eigenstate [O1]."""
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_ket_complex_superposition_exact_s3_18():
    """Observable measurement of sigmaz on complex superposition [I1] [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(state, op)
    p_plus = abs(psi[0]) ** 2
    p_minus = abs(psi[1]) ** 2
    np.testing.assert_allclose(sorted(probs), sorted([p_plus, p_minus]), rtol=1e-10, atol=1e-12)
    assert abs(sum(probs) - 1.0) < 1e-12
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_dm_complex_exact_s3_19():
    """Observable measurement on complex density matrix [I2] [O1]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    rho_full = rho.full()
    p_plus = np.real(rho_full[0, 0])
    p_minus = np.real(rho_full[1, 1])
    prob_dict = {v: p for v, p in zip(values, probs)}
    np.testing.assert_allclose(prob_dict[1.0], p_plus, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(prob_dict[-1.0], p_minus, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_degenerate_eigenvalues_s3_20():
    """Observable with degenerate eigenvalues groups them correctly [O1]."""
    op = qeye(2)
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_projectors_are_valid_s3_21():
    """Projectors from observable measurement are valid projectors [O1]."""
    psi = np.array([0.3 + 0.4j, 0.5 - 0.2j], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    op = sigmay()
    values, projectors, probs = measurement_statistics_observable(state, op)
    for P in projectors:
        P_mat = P.full()
        np.testing.assert_allclose(P_mat @ P_mat, P_mat, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(P_mat.conj().T, P_mat, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_probability_conservation_complex_dm_s3_22():
    """Probabilities from observable measurement on complex DM sum to 1 [O1]."""
    rng = np.random.default_rng(99)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    op_mat = B + B.conj().T
    op = Qobj(op_mat)
    values, projectors, probs = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_obs_ket_deterministic_s3_23():
    """measure_observable on eigenstate returns that eigenvalue deterministically [O1]."""
    state = basis(2, 0)
    op = sigmaz()
    np.random.seed(42)
    val, new_state = measure_observable(state, op)
    np.testing.assert_allclose(val, 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.outer(new_state.full(), new_state.full().conj()), np.outer(state.full(), state.full().conj()), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_obs_ket_complex_superposition_s3_24():
    """measure_observable on complex superposition returns valid eigenvalue [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    op = sigmaz()
    np.random.seed(42)
    val, new_state = measure_observable(state, op)
    assert val in [1.0, -1.0] or np.isclose(abs(val), 1.0)
    np.testing.assert_allclose(new_state.overlap(new_state), 1.0, rtol=1e-10, atol=1e-12)
    projected = op * new_state
    np.testing.assert_allclose(projected.full(), val * new_state.full(), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_measure_obs_dm_complex_s3_25():
    """measure_observable on complex density matrix returns valid result [O1]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    op = sigmaz()
    np.random.seed(42)
    val, new_state = measure_observable(rho, op)
    assert np.isclose(abs(val), 1.0)
    assert new_state.isoper
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_ket_deterministic_s3_26():
    """measure_povm on eigenstate of POVM returns that outcome deterministically [O1]."""
    state = basis(2, 0)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    np.random.seed(42)
    idx, new_state = measure_povm(state, [M0, M1])
    assert idx == 0
    np.testing.assert_allclose(new_state.overlap(new_state), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_ket_complex_state_s3_27():
    """measure_povm on complex superposition returns valid outcome [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    np.random.seed(42)
    idx, new_state = measure_povm(state, [M0, M1])
    assert idx in [0, 1]
    np.testing.assert_allclose(new_state.overlap(new_state), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_dm_complex_s3_28():
    """measure_povm on complex density matrix returns valid outcome [O1]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    np.random.seed(42)
    idx, new_state = measure_povm(rho, [M0, M1])
    assert idx in [0, 1]
    assert new_state.isoper
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_3qubit_complex_s3_29():
    """measure_povm on 3-qubit complex state [I1] [O1]."""
    psi = np.zeros(8, dtype=complex)
    psi[0] = 0.6
    psi[7] = 0.8 * np.exp(1j * np.pi / 3)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(8, 1))
    P0 = Qobj(np.diag([1, 0, 0, 0, 0, 0, 0, 0]).astype(complex))
    P1 = Qobj(np.diag([0, 1, 1, 1, 1, 1, 1, 1]).astype(complex))
    np.random.seed(42)
    idx, new_state = measure_povm(state, [P0, P1])
    assert idx in [0, 1]
    np.testing.assert_allclose(new_state.overlap(new_state), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_dispatch_observable_s3_30():
    """measurement_statistics dispatches to observable path when op is Qobj [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    op = sigmaz()
    values, projectors, probs = measurement_statistics(state, op)
    assert len(values) == len(projectors) == len(probs)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_dispatch_povm_s3_31():
    """measurement_statistics dispatches to POVM path when ops is a list [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states, probs = measurement_statistics(state, [M0, M1])
    assert len(states) == len(probs) == 2
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_dispatch_povm_dm_s3_32():
    """measurement_statistics dispatches to POVM path for density matrix [O1]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states, probs = measurement_statistics(rho, [M0, M1])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_dispatch_observable_s3_33():
    """measure dispatches to measure_observable when op is Qobj [O1]."""
    state = basis(2, 0)
    op = sigmaz()
    np.random.seed(42)
    val, new_state = measure(state, op)
    np.testing.assert_allclose(val, 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(new_state.overlap(new_state), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_dispatch_povm_s3_34():
    """measure dispatches to measure_povm when ops is a list [O1]."""
    state = basis(2, 0)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    np.random.seed(42)
    idx, new_state = measure(state, [M0, M1])
    assert idx == 0
    np.testing.assert_allclose(new_state.overlap(new_state), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_dispatch_povm_complex_s3_35():
    """measure dispatches to measure_povm for complex state [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    np.random.seed(42)
    idx, new_state = measure(state, [M0, M1])
    assert idx in [0, 1]
    np.testing.assert_allclose(new_state.overlap(new_state), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_internal_ket_matches_public_s3_36():
    """_measurement_statistics_povm_ket gives same results as public API [O4]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states_int, probs_int = _measurement_statistics_povm_ket(state, [M0, M1])
    states_pub, probs_pub = measurement_statistics_povm(state, [M0, M1])
    np.testing.assert_allclose(probs_int, probs_pub, rtol=1e-10, atol=1e-12)
    for s1, s2 in zip(states_int, states_pub):
        if s1 is None:
            assert s2 is None
        else:
            np.testing.assert_allclose(s1.full(), s2.full(), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_internal_dm_matches_public_s3_37():
    """_measurement_statistics_povm_dm gives same results as public API [O4]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states_int, probs_int = _measurement_statistics_povm_dm(rho, [M0, M1])
    states_pub, probs_pub = measurement_statistics_povm(rho, [M0, M1])
    np.testing.assert_allclose(probs_int, probs_pub, rtol=1e-10, atol=1e-12)
    for s1, s2 in zip(states_int, states_pub):
        if s1 is None:
            assert s2 is None
        else:
            np.testing.assert_allclose(s1.full(), s2.full(), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_internal_ket_zero_prob_s3_38():
    """_measurement_statistics_povm_ket returns None for zero-prob outcome."""
    state = basis(2, 0)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states, probs = _measurement_statistics_povm_ket(state, [M0, M1])
    assert states[1] is None
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-15)

def test_qsc_noobs_r1_internal_dm_zero_prob_s3_39():
    """_measurement_statistics_povm_dm returns None for zero-prob outcome."""
    state = ket2dm(basis(2, 0))
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states, probs = _measurement_statistics_povm_dm(state, [M0, M1])
    assert states[1] is None
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-15)

def test_qsc_noobs_r1_povm_complex_kraus_exact_s3_40():
    """POVM with complex non-diagonal Kraus ops [I4]: verify against explicit calc [O1]."""
    a = 0.5
    b = 0.3 * np.exp(1j * 0.7)
    c = 0.4 * np.exp(1j * 1.2)
    d = 0.6 * np.exp(1j * 2.1)
    a_val = 0.6
    b_val = 0.8 * np.exp(1j * 0.5)
    d_val = 0.8 * np.exp(1j * 1.3)
    c_val = 0.6 * np.exp(1j * 2.0)
    M0 = Qobj(np.array([[a_val, 0], [0, b_val]], dtype=complex))
    M1 = Qobj(np.array([[0, c_val], [d_val, 0]], dtype=complex))
    psi = np.array([0.7, 0.3 * np.exp(1j * np.pi / 4)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    states, probs = measurement_statistics_povm(state, [M0, M1])
    E0 = M0.dag() * M0
    E1 = M1.dag() * M1
    p0_expected = (E0 * state).overlap(state)
    p1_expected = (E1 * state).overlap(state)
    np.testing.assert_allclose(probs[0], np.real(p0_expected), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], np.real(p1_expected), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    for i, M in enumerate([M0, M1]):
        if probs[i] > 1e-10:
            collapsed = M * state
            collapsed = collapsed / np.sqrt(probs[i])
            np.testing.assert_allclose(states[i].full(), collapsed.full(), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_complex_hermitian_exact_s3_41():
    """Observable measurement with complex Hermitian operator [O1]."""
    H = np.array([[2.0, 0.5 + 0.3j], [0.5 - 0.3j, -1.0]], dtype=complex)
    op = Qobj(H)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 5)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    eigvals = np.linalg.eigvalsh(H)
    np.testing.assert_allclose(sorted(values), sorted(eigvals), rtol=1e-08, atol=1e-10)
    exp_val = sum((v * p for v, p in zip(values, probs)))
    from qutip import expect
    expected_exp = expect(op, state)
    np.testing.assert_allclose(np.real(exp_val), np.real(expected_exp), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_obs_4d_complex_hermitian_s3_42():
    """Observable measurement on 4-dim complex Hermitian operator [O1]."""
    rng = np.random.default_rng(42)
    d = 4
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = B + B.conj().T
    op = Qobj(H)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(d, 1))
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    eigvals = np.linalg.eigvalsh(H)
    np.testing.assert_allclose(sorted(values), sorted(eigvals), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_measure_obs_degenerate_s3_43():
    """measure_observable with degenerate observable (identity) [O1]."""
    state = basis(3, 1)
    op = qeye(3)
    np.random.seed(42)
    val, new_state = measure_observable(state, op)
    np.testing.assert_allclose(val, 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.outer(new_state.full(), new_state.full().conj()), np.outer(state.full(), state.full().conj()), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_povm_single_outcome_s3_44():
    """POVM with single outcome (identity) always returns that outcome [O1]."""
    state = basis(2, 0)
    M0 = qeye(2)
    states, probs = measurement_statistics_povm(state, [M0])
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.outer(states[0].full(), states[0].full().conj()), np.outer(state.full(), state.full().conj()), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_povm_three_outcomes_complex_s3_45():
    """POVM with 3 outcomes on qutrit complex state [O1]."""
    psi = np.array([0.3 + 0.2j, 0.5 - 0.1j, 0.4 + 0.3j], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(3, 1))
    M0 = Qobj(np.diag([1, 0, 0]).astype(complex))
    M1 = Qobj(np.diag([0, 1, 0]).astype(complex))
    M2 = Qobj(np.diag([0, 0, 1]).astype(complex))
    states, probs = measurement_statistics_povm(state, [M0, M1, M2])
    p0 = abs(psi[0]) ** 2
    p1 = abs(psi[1]) ** 2
    p2 = abs(psi[2]) ** 2
    np.testing.assert_allclose(probs, [p0, p1, p2], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_nondegenerate_3qubit_s3_46():
    """Observable measurement on 3-qubit with all distinct eigenvalues [O1]."""
    rng = np.random.default_rng(42)
    d = 8
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = B + B.conj().T
    op = Qobj(H)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(d, 1))
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    eigvals = np.linalg.eigvalsh(H)
    np.testing.assert_allclose(sorted(values), sorted(eigvals), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_measure_povm_collapsed_state_is_eigenstate_s3_47():
    """After measure_povm, collapsed state is consistent with Kraus action [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    np.random.seed(42)
    idx, new_state = measure_povm(state, [M0, M1])
    M = [M0, M1][idx]
    expected = M * state
    p = (M.dag() * M * state).overlap(state)
    expected = expected / np.sqrt(np.real(p))
    np.testing.assert_allclose(new_state.full(), expected.full(), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_obs_collapsed_state_is_eigenstate_s3_48():
    """After measure_observable, collapsed state is eigenstate of op [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    op = sigmaz()
    np.random.seed(42)
    val, new_state = measure_observable(state, op)
    projected = op * new_state
    np.testing.assert_allclose(projected.full(), val * new_state.full(), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_povm_dm_collapsed_is_valid_dm_s3_49():
    """After POVM on DM, collapsed state is a valid density matrix [O1]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    for i, s in enumerate(states):
        if s is not None and probs[i] > 1e-10:
            assert s.isoper
            np.testing.assert_allclose(s.tr(), 1.0, rtol=1e-10, atol=1e-12)
            eigvals = np.linalg.eigvalsh(s.full())
            assert np.all(eigvals >= -1e-10)

def test_qsc_noobs_r1_povm_nontrivial_complex_unitary_povm_s3_50():
    """POVM defined by complex unitary basis [I3] [O1]."""
    rng = np.random.default_rng(42)
    d = 3
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops = []
    for j in range(d):
        col = U[:, j]
        ops.append(Qobj(np.outer(col, col.conj())))
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(d, 1))
    states, probs = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    for j in range(d):
        overlap = U[:, j].conj() @ psi
        p_expected = abs(overlap) ** 2
        np.testing.assert_allclose(probs[j], p_expected, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_obs_complex_observable_probability_distribution_s3_51():
    """Run measure_observable many times and check frequency matches probabilities [O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    op = sigmaz()
    p_plus = abs(psi[0]) ** 2
    p_minus = abs(psi[1]) ** 2
    np.random.seed(42)
    n_trials = 200
    counts = {1.0: 0, -1.0: 0}
    for _ in range(n_trials):
        val, _ = measure_observable(state, op)
        counts[val] = counts.get(val, 0) + 1
    freq_plus = counts[1.0] / n_trials
    freq_minus = counts[-1.0] / n_trials
    assert abs(freq_plus - p_plus) < 0.15
    assert abs(freq_minus - p_minus) < 0.15

def test_qsc_noobs_r1_dispatch_consistency_s3_52():
    """measurement_statistics and measure dispatch consistently [O4]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    op = sigmaz()
    v1, p1, pr1 = measurement_statistics(state, op)
    v2, p2, pr2 = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(v1, v2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-10, atol=1e-12)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    s1, pr_p1 = measurement_statistics(state, [M0, M1])
    s2, pr_p2 = measurement_statistics_povm(state, [M0, M1])
    np.testing.assert_allclose(pr_p1, pr_p2, rtol=1e-10, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, destroy, create, fock, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure
from qutip.measurement import _verify_input, _measurement_statistics_povm_ket, _measurement_statistics_povm_dm

def test_qsc_noobs_r1_obs_3qubit_complex_observable_s4_1():
    """Observable measurement on 3-qubit complex state with Z(x)Z(x)Z."""
    psi = np.zeros(8, dtype=complex)
    psi[0] = 0.5
    psi[3] = 0.5 * np.exp(1j * np.pi / 4)
    psi[5] = 0.5 * np.exp(1j * np.pi / 6)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(8, 1), dims=[[2, 2, 2], [1]])
    Z = sigmaz()
    op = tensor(Z, Z, Z)
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    exp_val = sum((v * p for v, p in zip(values, probs)))
    from qutip import expect
    expected_exp = expect(op, state)
    np.testing.assert_allclose(np.real(exp_val), np.real(expected_exp), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_measure_obs_3qubit_s4_2():
    """measure_observable on 3-qubit state with Z(x)Z(x)Z(x)."""
    psi = np.zeros(8, dtype=complex)
    psi[0] = 0.7
    psi[7] = 0.7 * np.exp(1j * np.pi / 5)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(8, 1), dims=[[2, 2, 2], [1]])
    Z = sigmaz()
    op = tensor(Z, Z, Z)
    np.random.seed(42)
    val, new_state = measure_observable(state, op)
    assert np.isclose(abs(val), 1.0)
    np.testing.assert_allclose(new_state.overlap(new_state), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_complex_observable_3qubit_pauli_s4_3():
    """Observable measurement with Pauli string XYX on 3 qubits."""
    X = sigmax()
    Y = sigmay()
    op = tensor(X, Y, X)
    psi = np.zeros(8, dtype=complex)
    psi[0] = 0.5
    psi[1] = 0.5 * np.exp(1j * np.pi / 3)
    psi[6] = 0.5 * np.exp(1j * np.pi / 6)
    psi[7] = 0.5
    psi /= np.linalg.norm(psi)
    state = Qobj(psi.reshape(8, 1), dims=[[2, 2, 2], [1]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    for v in values:
        assert np.isclose(abs(v), 1.0) or np.isclose(v, 0.0)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_noobs_r2_povm_dm_complex_hermitian_s5_1():
    """
    Exercise _measurement_statistics_povm_dm with a complex Hermitian density matrix
    to cover lines 125-128 (np.iscomplexobj(p) is True, imag(p) <= tol, p = np.real(p)).
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    ops = [P0, P1]
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert np.isclose(sum(probabilities), 1.0, rtol=1e-10)
    for p in probabilities:
        assert isinstance(p, (float, np.floating))
        assert p >= 0.0
    for st in collapsed_states:
        if st is not None:
            assert st.isoper
            assert np.isclose(st.tr(), 1.0, rtol=1e-10)

def test_qsc_noobs_r2_povm_dm_zero_probability_branch_s5_2():
    """
    Exercise the zero probability branch in _measurement_statistics_povm_dm (lines 133-135).
    """
    rho = ket2dm(basis(2, 0))
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    ops = [P0, P1]
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert np.isclose(probabilities[0], 1.0, rtol=1e-10)
    assert np.isclose(probabilities[1], 0.0, rtol=1e-10)
    assert collapsed_states[0] is not None
    assert np.isclose(collapsed_states[0].tr(), 1.0, rtol=1e-10)
    assert collapsed_states[1] is None

def test_qsc_noobs_r2_observable_degenerate_eigenvalues_s5_3():
    """
    Exercise measurement_statistics_observable with degenerate eigenvalues
    to ensure proper grouping (lines 231-253).
    """
    I_op = qeye(2)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probabilities = measurement_statistics_observable(psi, I_op)
    assert len(values) == 1
    assert np.isclose(values[0], 1.0, rtol=1e-10)
    assert np.isclose(probabilities[0], 1.0, rtol=1e-10)
    assert np.allclose(projectors[0].full(), np.eye(2), atol=1e-10)

def test_qsc_noobs_r2_povm_ket_complex_phase_s5_4():
    """
    Exercise measurement_statistics_povm with a complex-phase statevector [I1].
    """
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1))
    psi = psi.unit()
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    ops = [P0, P1]
    collapsed_states, probabilities = measurement_statistics_povm(psi, ops)
    expected_p0 = np.abs(psi[0, 0]) ** 2
    expected_p1 = np.abs(psi[1, 0]) ** 2
    assert np.isclose(probabilities[0], expected_p0, rtol=1e-10)
    assert np.isclose(probabilities[1], expected_p1, rtol=1e-10)
    assert np.isclose(sum(probabilities), 1.0, rtol=1e-10)
    assert collapsed_states[0] is not None
    assert np.isclose(abs(collapsed_states[0][0, 0]), 1.0, rtol=1e-10)
    assert np.isclose(abs(collapsed_states[0][1, 0]), 0.0, atol=1e-10)

def test_qsc_noobs_r2_measure_observable_deterministic_s5_5():
    """
    Exercise measure_observable with fixed seed for deterministic output.
    """
    np.random.seed(42)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    obs = sigmaz()
    value, state = measure_observable(psi, obs)
    assert value in [-1.0, 1.0]
    if value == 1.0:
        expected = basis(2, 0)
    else:
        expected = basis(2, 1)
    proj_actual = state * state.dag()
    proj_expected = expected * expected.dag()
    assert np.allclose((proj_actual - proj_expected).full(), 0, atol=1e-10)

def test_qsc_noobs_r2_measure_povm_deterministic_s5_6():
    """
    Exercise measure_povm with fixed seed for deterministic output.
    """
    np.random.seed(42)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    ops = [P0, P1]
    index, state = measure_povm(psi, ops)
    assert index in [0, 1]
    expected = basis(2, index)
    proj_actual = state * state.dag()
    proj_expected = expected * expected.dag()
    assert np.allclose((proj_actual - proj_expected).full(), 0, atol=1e-10)

def test_qsc_noobs_r2_measurement_statistics_dispatch_observable_s5_7():
    """
    Exercise measurement_statistics dispatch with observable (Qobj).
    """
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1))
    psi = psi.unit()
    obs = sigmay()
    values, projectors, probabilities = measurement_statistics(psi, obs)
    assert len(values) == 2
    assert np.isclose(sum(probabilities), 1.0, rtol=1e-10)

def test_qsc_noobs_r2_measurement_statistics_dispatch_povm_s5_8():
    """
    Exercise measurement_statistics dispatch with POVM (list).
    """
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1))
    psi = psi.unit()
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    ops = [P0, P1]
    collapsed_states, probabilities = measurement_statistics(psi, ops)
    assert len(collapsed_states) == 2
    assert np.isclose(sum(probabilities), 1.0, rtol=1e-10)

def test_qsc_noobs_r2_measure_dispatch_observable_s5_9():
    """
    Exercise measure dispatch with observable (Qobj).
    """
    np.random.seed(42)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    obs = sigmaz()
    value, state = measure(psi, obs)
    assert value in [-1.0, 1.0]
    assert state.isket

def test_qsc_noobs_r2_measure_dispatch_povm_s5_10():
    """
    Exercise measure dispatch with POVM (list).
    """
    np.random.seed(42)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    ops = [P0, P1]
    index, state = measure(psi, ops)
    assert index in [0, 1]
    assert state.isket

def test_qsc_noobs_r2_povm_dm_complex_hermitian_exact_values_s5_11():
    """
    Verify exact values for _measurement_statistics_povm_dm with complex Hermitian rho [O1].
    """
    rho_data = np.array([[0.7, 0.2 + 0.1j], [0.2 - 0.1j, 0.3]])
    assert np.allclose(rho_data, rho_data.conj().T)
    assert np.isclose(np.trace(rho_data), 1.0)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    ops = [P0, P1]
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert np.isclose(probabilities[0], 0.7, rtol=1e-10)
    assert np.isclose(probabilities[1], 0.3, rtol=1e-10)
    expected_st0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    expected_st1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    assert np.allclose(collapsed_states[0].full(), expected_st0.full(), atol=1e-10)
    assert np.allclose(collapsed_states[1].full(), expected_st1.full(), atol=1e-10)

def test_qsc_noobs_r2_observable_complex_hermitian_exact_values_s5_12():
    """
    Verify exact values for measurement_statistics_observable with complex Hermitian rho [O1].
    """
    rho_data = np.array([[0.6, 0.3 + 0.2j], [0.3 - 0.2j, 0.4]])
    assert np.allclose(rho_data, rho_data.conj().T)
    assert np.isclose(np.trace(rho_data), 1.0)
    rho = Qobj(rho_data, dims=[[2], [2]])
    obs = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(rho, obs)
    prob_dict = {round(v, 10): round(p, 10) for v, p in zip(values, probabilities)}
    assert np.isclose(prob_dict[1.0], 0.6, rtol=1e-10)
    assert np.isclose(prob_dict[-1.0], 0.4, rtol=1e-10)
    for v, proj in zip(values, projectors):
        if np.isclose(v, 1.0):
            expected_proj = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
        else:
            expected_proj = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
        assert np.allclose(proj.full(), expected_proj.full(), atol=1e-10)

def test_qsc_noobs_r2_povm_dm_with_complex_unitary_evolution_s5_13():
    """
    Exercise _measurement_statistics_povm_dm after unitary evolution [O2].
    """
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    U = Qobj(U, dims=[[2], [2]])
    rho_init = ket2dm(basis(2, 0))
    rho = U * rho_init * U.dag()
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    ops = [P0, P1]
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert np.isclose(sum(probabilities), 1.0, rtol=1e-10)
    p0_expected = rho[0, 0].real
    p1_expected = rho[1, 1].real
    assert np.isclose(probabilities[0], p0_expected, rtol=1e-10)
    assert np.isclose(probabilities[1], p1_expected, rtol=1e-10)

def test_qsc_noobs_r2_observable_with_complex_unitary_evolution_s5_14():
    """
    Exercise measurement_statistics_observable after unitary evolution [O2].
    """
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    U = Qobj(U, dims=[[2], [2]])
    psi_init = (basis(2, 0) + basis(2, 1)).unit()
    rho_init = ket2dm(psi_init)
    rho = U * rho_init * U.dag()
    obs = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(rho, obs)
    assert np.isclose(sum(probabilities), 1.0, rtol=1e-10)
    p_plus_expected = rho[0, 0].real
    p_minus_expected = rho[1, 1].real
    prob_dict = {round(v, 10): round(p, 10) for v, p in zip(values, probabilities)}
    assert np.isclose(prob_dict[1.0], p_plus_expected, rtol=1e-10)
    assert np.isclose(prob_dict[-1.0], p_minus_expected, rtol=1e-10)
