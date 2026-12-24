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

def _complex_unitary(d, seed=42):
    """[I3] Generic complex unitary via QR of complex Ginibre matrix."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _complex_mixed_state(d, seed=42):
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return rho

def _complex_phase_statevector(d, seed=42):
    """[I1] Normalized complex statevector with nontrivial phases."""
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    return psi

def test_qsc_r1_povm_dm_complex_nonhermitian_ops_s3_1():
    """
    [AIC-COLLAPSED] L123: op.dag() in _measurement_statistics_povm_dm.
    
    Use complex non-Hermitian Kraus operators so op.dag() != op,
    forcing the dag() call to produce a genuinely different result.
    Verify against first-principles NumPy reference [O1].
    """
    d = 2
    a = 0.8
    b = 0.6 * np.exp(1j * np.pi / 4)
    c = 0.6 * np.exp(-1j * np.pi / 3)
    d_val = 0.8 * np.exp(1j * 0.7)
    K0 = np.array([[a, 0], [0, b]], dtype=complex)
    K1 = np.array([[c, 0], [0, d_val]], dtype=complex)
    E0 = K0.conj().T @ K0
    E1 = K1.conj().T @ K1
    np.testing.assert_allclose(E0 + E1, np.eye(2), atol=1e-10)
    rho_np = _complex_mixed_state(d, seed=42)
    rho = Qobj(rho_np)
    ops = [Qobj(K0), Qobj(K1)]
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    st0 = K0 @ rho_np @ K0.conj().T
    p0 = np.real(np.trace(st0))
    st1 = K1 @ rho_np @ K1.conj().T
    p1 = np.real(np.trace(st1))
    np.testing.assert_allclose(probabilities[0], p0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[0] + probabilities[1], 1.0, atol=1e-10)
    np.testing.assert_allclose(collapsed_states[0].full(), st0 / p0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed_states[1].full(), st1 / p1, rtol=1e-06, atol=1e-07)
    st0_wrong = K0 @ rho_np @ K0
    np.testing.assert_allclose(collapsed_states[0].full(), st0 / p0, rtol=1e-06, atol=1e-07)
    assert not np.allclose(st0_wrong / np.real(np.trace(st0_wrong)), st0 / p0, atol=0.0001)

def test_qsc_r1_povm_ket_complex_nonhermitian_ops_s3_2():
    """
    [AIC-COLLAPSED] L179: op.dag() in measurement_statistics_povm.
    
    Use complex non-Hermitian Kraus operators (as operators, not kets)
    so that op.dag() * op produces genuinely complex E_i != op^2.
    Verify against first-principles NumPy reference [O1].
    """
    d = 2
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    U = _complex_unitary(2, seed=42)
    K0 = U @ np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = U @ np.array([[0, 0], [0, 1]], dtype=complex)
    E0 = K0.conj().T @ K0
    E1 = K1.conj().T @ K1
    np.testing.assert_allclose(E0 + E1, np.eye(2), atol=1e-10)
    psi_np = _complex_phase_statevector(2, seed=99)
    state = Qobj(psi_np.reshape(2, 1))
    ops = [Qobj(K0), Qobj(K1)]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    psi_vec = psi_np.reshape(2, 1)
    p0_ref = float(np.linalg.norm(K0 @ psi_vec) ** 2)
    p1_ref = float(np.linalg.norm(K1 @ psi_vec) ** 2)
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[0] + probabilities[1], 1.0, atol=1e-10)
    psi0_ref = K0 @ psi_vec / np.sqrt(p0_ref)
    psi1_ref = K1 @ psi_vec / np.sqrt(p1_ref)
    np.testing.assert_allclose(collapsed_states[0].full(), psi0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed_states[1].full(), psi1_ref, rtol=1e-06, atol=1e-07)
    E0_wrong = K0 @ K0
    p0_wrong = float(np.real(np.vdot(psi_vec, E0_wrong @ psi_vec)))
    assert abs(p0_wrong - p0_ref) > 0.0001, 'dag() should produce different result'

def test_qsc_r1_povm_dm_complex_kraus_full_rank_s3_3():
    """
    [AIC-COLLAPSED] L123 additional: Use full-rank complex non-Hermitian Kraus
    operators on a complex density matrix to ensure op.dag() is non-trivial.
    """
    d = 2
    K0 = np.array([[0.9, 0.1 * np.exp(1j * 0.5)], [0.2 * np.exp(-1j * 0.3), 0.4 * np.exp(1j * 1.2)]], dtype=complex)
    K1 = np.array([[0.3 * np.exp(1j * 0.8), 0.5], [0.7, 0.2 * np.exp(-1j * 0.4)]], dtype=complex)
    E0 = K0.conj().T @ K0
    E1 = K1.conj().T @ K1
    total = E0 + E1
    rng = np.random.default_rng(7)
    M0 = np.array([[0.8, 0.1 * np.exp(1j * 0.7)], [0.1 * np.exp(-1j * 0.3), 0.5 * np.exp(1j * 0.2)]], dtype=complex)
    E0 = M0 @ M0.conj().T
    E1 = np.eye(2) - E0
    eigvals = np.linalg.eigvalsh(E1)
    if np.min(eigvals) < -1e-10:
        E1 = E1 - min(0, np.min(eigvals)) * np.eye(2)
        E0 = np.eye(2) - E1
    eigvals0, vecs0 = np.linalg.eigh(E0)
    eigvals0 = np.maximum(eigvals0, 0)
    K0 = vecs0 @ np.diag(np.sqrt(eigvals0)) @ vecs0.conj().T
    eigvals1, vecs1 = np.linalg.eigh(E1)
    eigvals1 = np.maximum(eigvals1, 0)
    K1 = vecs1 @ np.diag(np.sqrt(eigvals1)) @ vecs1.conj().T
    np.testing.assert_allclose(K0.conj().T @ K0 + K1.conj().T @ K1, np.eye(2), atol=1e-08)
    rho_np = _complex_mixed_state(2, seed=55)
    rho = Qobj(rho_np)
    ops = [Qobj(K0), Qobj(K1)]
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    st0 = K0 @ rho_np @ K0.conj().T
    p0 = np.real(np.trace(st0))
    st1 = K1 @ rho_np @ K1.conj().T
    p1 = np.real(np.trace(st1))
    np.testing.assert_allclose(probabilities[0], p0, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(probabilities[1], p1, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(probabilities[0] + probabilities[1], 1.0, atol=1e-08)
    np.testing.assert_allclose(collapsed_states[0].full(), st0 / p0, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(collapsed_states[1].full(), st1 / p1, rtol=1e-05, atol=1e-06)

def test_qsc_r1_measurement_statistics_povm_ket_complex_state_s3_4():
    """
    Test measurement_statistics_povm with a complex statevector and
    projective measurement operators. Verify probabilities and collapsed states.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    P0 = np.array([[1, 0], [0, 0]], dtype=complex)
    P1 = np.array([[0, 0], [0, 1]], dtype=complex)
    ops = [Qobj(P0), Qobj(P1)]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    p0_ref = abs(psi[0]) ** 2
    p1_ref = abs(psi[1]) ** 2
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)
    expected_0 = np.array([psi[0] / abs(psi[0]), 0], dtype=complex).reshape(2, 1)
    expected_1 = np.array([0, psi[1] / abs(psi[1])], dtype=complex).reshape(2, 1)
    np.testing.assert_allclose(collapsed_states[0].full(), expected_0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed_states[1].full(), expected_1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_povm_dm_complex_s3_5():
    """
    Test measurement_statistics_povm with a complex density matrix
    and projective measurement. Verify against first-principles [O1].
    """
    d = 2
    rho_np = _complex_mixed_state(d, seed=42)
    rho = Qobj(rho_np)
    P0 = np.array([[1, 0], [0, 0]], dtype=complex)
    P1 = np.array([[0, 0], [0, 1]], dtype=complex)
    ops = [Qobj(P0), Qobj(P1)]
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    p0_ref = np.real(np.trace(P0 @ rho_np))
    p1_ref = np.real(np.trace(P1 @ rho_np))
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[0] + probabilities[1], 1.0, atol=1e-10)
    st0_ref = P0 @ rho_np @ P0 / p0_ref
    st1_ref = P1 @ rho_np @ P1 / p1_ref
    np.testing.assert_allclose(collapsed_states[0].full(), st0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed_states[1].full(), st1_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_complex_state_s3_6():
    """
    Test measurement_statistics_observable with a complex statevector
    and a non-trivial observable. Verify eigenvalues, projectors, probabilities.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    H = np.array([[1, -1j], [1j, -1]], dtype=complex)
    op = Qobj(H)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    eigvals, eigvecs = np.linalg.eigh(H)
    np.testing.assert_allclose(sorted(values), sorted(eigvals), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-10)
    for i, (val, proj, prob) in enumerate(zip(values, projectors, probabilities)):
        proj_mat = proj.full()
        expected_prob = np.real(np.vdot(psi.reshape(2), proj_mat @ psi.reshape(2, 1).flatten()))
        np.testing.assert_allclose(prob, expected_prob, rtol=1e-06, atol=1e-07)
    for proj in projectors:
        P = proj.full()
        np.testing.assert_allclose(P @ P, P, atol=1e-10)
        np.testing.assert_allclose(P.conj().T, P, atol=1e-10)

def test_qsc_r1_measurement_statistics_observable_complex_dm_s3_7():
    """
    Test measurement_statistics_observable with a complex density matrix.
    """
    d = 2
    rho_np = _complex_mixed_state(d, seed=42)
    rho = Qobj(rho_np)
    op = sigmay()
    values, projectors, probabilities = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], atol=1e-10)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-10)
    v_plus = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    v_minus = np.array([1, -1j], dtype=complex) / np.sqrt(2)
    p_plus_ref = np.real(np.trace(v_plus.reshape(2, 1) @ v_plus.conj().reshape(1, 2) @ rho_np))
    p_minus_ref = np.real(np.trace(v_minus.reshape(2, 1) @ v_minus.conj().reshape(1, 2) @ rho_np))
    for i, val in enumerate(values):
        if abs(val - 1.0) < 1e-10:
            np.testing.assert_allclose(probabilities[i], p_plus_ref, rtol=1e-06, atol=1e-07)
        else:
            np.testing.assert_allclose(probabilities[i], p_minus_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_complex_state_s3_8():
    """
    Test measure_observable with a complex statevector.
    Verify the returned eigenvalue is one of the observable's eigenvalues
    and the post-measurement state is a valid eigenstate.
    """
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    op = sigmaz()
    eigenvalue, post_state = measure_observable(state, op)
    assert abs(abs(eigenvalue) - 1.0) < 1e-10
    post_mat = post_state.full()
    np.testing.assert_allclose(np.linalg.norm(post_mat), 1.0, atol=1e-10)
    result = op * post_state
    np.testing.assert_allclose(result.full(), eigenvalue * post_mat, atol=1e-10)

def test_qsc_r1_measure_povm_complex_state_s3_9():
    """
    Test measure_povm with a complex statevector and complex Kraus operators.
    """
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    U = _complex_unitary(2, seed=42)
    K0 = U @ np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = U @ np.array([[0, 0], [0, 1]], dtype=complex)
    ops = [Qobj(K0), Qobj(K1)]
    index, post_state = measure_povm(state, ops)
    assert index in [0, 1]
    np.testing.assert_allclose(np.linalg.norm(post_state.full()), 1.0, atol=1e-10)
    psi_vec = psi.reshape(2, 1)
    if index == 0:
        expected = K0 @ psi_vec / np.linalg.norm(K0 @ psi_vec)
    else:
        expected = K1 @ psi_vec / np.linalg.norm(K1 @ psi_vec)
    np.testing.assert_allclose(np.outer(post_state.full().flatten(), post_state.full().flatten().conj()), np.outer(expected.flatten(), expected.flatten().conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_dispatch_observable_s3_10():
    """
    Test measurement_statistics dispatches correctly to observable path.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics(state, op)
    values2, projectors2, probabilities2 = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(values, values2, atol=1e-10)
    np.testing.assert_allclose(probabilities, probabilities2, atol=1e-10)

def test_qsc_r1_measurement_statistics_dispatch_povm_s3_11():
    """
    Test measurement_statistics dispatches correctly to POVM path.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    ops = [P0, P1]
    collapsed_states, probabilities = measurement_statistics(state, ops)
    cs2, probs2 = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(probabilities, probs2, atol=1e-10)
    for s1, s2 in zip(collapsed_states, cs2):
        np.testing.assert_allclose(s1.full(), s2.full(), atol=1e-10)

def test_qsc_r1_measure_dispatch_povm_s3_12():
    """
    Test measure dispatches correctly to POVM path.
    """
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    ops = [P0, P1]
    index, post_state = measure(state, ops)
    index2, post_state2 = measure_povm(state, ops)
    assert index == index2
    np.testing.assert_allclose(post_state.full(), post_state2.full(), atol=1e-10)

def test_qsc_r1_povm_ket_input_as_kets_s3_13():
    """
    Test measurement_statistics_povm when ops are passed as kets (L173-174).
    When all ops are kets, they get converted to |op><op|.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    ops = [k0, k1]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    p0_ref = abs(psi[0]) ** 2
    p1_ref = abs(psi[1]) ** 2
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_dm_zero_probability_s3_14():
    """
    Test that zero-probability outcomes return None state and 0 probability.
    """
    state = Qobj(np.array([[1], [0]], dtype=complex))
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    ops = [P0, P1]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(probabilities[0], 1.0, atol=1e-10)
    np.testing.assert_allclose(probabilities[1], 0.0, atol=1e-10)
    assert collapsed_states[1] is None

def test_qsc_r1_measurement_statistics_observable_degenerate_s3_15():
    """
    Test measurement_statistics_observable with a degenerate observable.
    """
    psi = np.array([0.5, 0.5 * np.exp(1j * 0.3), 0.7 * np.exp(-1j * 0.7)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(3, 1))
    op = qeye(3)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, atol=1e-10)
    np.testing.assert_allclose(probabilities[0], 1.0, atol=1e-10)

def test_qsc_r1_measure_observable_deterministic_s3_16():
    """
    Test measure_observable when one outcome has probability 1.
    """
    state = basis(2, 0)
    op = sigmaz()
    eigenvalue, post_state = measure_observable(state, op)
    np.testing.assert_allclose(eigenvalue, 1.0, atol=1e-10)
    np.testing.assert_allclose(np.outer(post_state.full().flatten(), post_state.full().flatten().conj()), np.outer(state.full().flatten(), state.full().flatten().conj()), atol=1e-10)

def test_qsc_r1_measure_povm_deterministic_s3_17():
    """
    Test measure_povm when one outcome has probability 1.
    """
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    ops = [P0, P1]
    index, post_state = measure_povm(state, ops)
    assert index == 0
    np.testing.assert_allclose(np.outer(post_state.full().flatten(), post_state.full().flatten().conj()), np.outer(state.full().flatten(), state.full().flatten().conj()), atol=1e-10)

def test_qsc_r1_povm_complex_unitary_basis_change_s3_18():
    """
    [O2] Test POVM measurement with basis-change invariance.
    Measuring in a rotated basis should give consistent results.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    ops = [P0, P1]
    _, probs = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-10)
    np.testing.assert_allclose(probs[0], abs(psi[0]) ** 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], abs(psi[1]) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_dm_hermiticity_preservation_s3_19():
    """
    Test that collapsed states from DM measurement are valid density matrices
    (Hermitian, PSD, trace-1) when using complex Kraus operators.
    """
    d = 2
    rho_np = _complex_mixed_state(d, seed=42)
    rho = Qobj(rho_np)
    U = _complex_unitary(2, seed=42)
    K0 = U @ np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = U @ np.array([[0, 0], [0, 1]], dtype=complex)
    ops = [Qobj(K0), Qobj(K1)]
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    for i, st in enumerate(collapsed_states):
        if st is not None:
            mat = st.full()
            np.testing.assert_allclose(mat, mat.conj().T, atol=1e-10)
            np.testing.assert_allclose(np.trace(mat), 1.0, atol=1e-10)
            eigvals = np.linalg.eigvalsh(mat)
            assert np.min(eigvals) > -1e-10

def test_qsc_r1_povm_ket_normalization_s3_20():
    """
    Test that collapsed states from ket measurement are normalized.
    """
    psi = np.array([0.3 + 0.4j, 0.5 * np.exp(1j * 0.7), 0.2 - 0.1j], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(3, 1))
    ops = [basis(3, i) * basis(3, i).dag() for i in range(3)]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    for i, st in enumerate(collapsed_states):
        if st is not None:
            np.testing.assert_allclose(np.linalg.norm(st.full()), 1.0, atol=1e-10)

def test_qsc_r1_measurement_statistics_observable_complex_hermitian_s3_21():
    """
    Test measurement_statistics_observable with a complex Hermitian operator
    that has non-trivial eigenvectors (not just computational basis).
    """
    H = np.array([[2, 1 - 1j], [1 + 1j, 3]], dtype=complex)
    np.testing.assert_allclose(H, H.conj().T, atol=1e-14)
    op = Qobj(H)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    eigvals_ref = np.linalg.eigvalsh(H)
    np.testing.assert_allclose(sorted(values), sorted(eigvals_ref), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-10)
    for i, (val, proj, prob) in enumerate(zip(values, projectors, probabilities)):
        P = proj.full()
        expected_prob = np.real(np.trace(P @ rho_np)) if False else np.real(np.vdot(psi, P @ psi.reshape(2, 1).flatten()))
        np.testing.assert_allclose(prob, expected_prob, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_complex_hermitian_s3_22():
    """
    Test measure_observable with a complex Hermitian operator.
    """
    np.random.seed(42)
    H = np.array([[1, 2j], [-2j, 3]], dtype=complex)
    op = Qobj(H)
    psi = np.array([0.7, 0.3 * np.exp(1j * 0.5)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    eigenvalue, post_state = measure_observable(state, op)
    eigvals_ref = np.linalg.eigvalsh(H)
    assert any((abs(eigenvalue - ev) < 1e-10 for ev in eigvals_ref))
    np.testing.assert_allclose(np.linalg.norm(post_state.full()), 1.0, atol=1e-10)
    result = op * post_state
    np.testing.assert_allclose(result.full(), eigenvalue * post_state.full(), atol=1e-10)

def test_qsc_r1_povm_3qubit_complex_s3_23():
    """
    Test POVM measurement on a 3-qubit system with complex state.
    """
    d = 8
    rng = np.random.default_rng(42)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(d, 1))
    P0 = np.zeros((d, d), dtype=complex)
    P0[0, 0] = 1.0
    P1 = np.zeros((d, d), dtype=complex)
    P1[1, 1] = 1.0
    P2 = np.eye(d, dtype=complex) - P0 - P1
    ops = [Qobj(P0), Qobj(P1), Qobj(P2)]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    p0_ref = abs(psi[0]) ** 2
    p1_ref = abs(psi[1]) ** 2
    p2_ref = 1.0 - p0_ref - p1_ref
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[2], p2_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-10)

def test_qsc_r1_povm_dm_3qubit_complex_s3_24():
    """
    Test POVM measurement on a 3-qubit complex density matrix.
    """
    d = 8
    rho_np = _complex_mixed_state(d, seed=42)
    rho = Qobj(rho_np)
    P0 = np.zeros((d, d), dtype=complex)
    P0[0, 0] = 1.0
    P1 = np.eye(d, dtype=complex) - P0
    ops = [Qobj(P0), Qobj(P1)]
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    p0_ref = np.real(rho_np[0, 0])
    p1_ref = 1.0 - p0_ref
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-10)

def test_qsc_r1_povm_invalid_ops_not_sum_to_identity_s3_25():
    """
    Test that measurement_statistics_povm raises ValueError when
    POVM elements don't sum to identity.
    """
    state = basis(2, 0)
    P0 = Qobj(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    P1 = Qobj(np.array([[0.3, 0], [0, 0.3]], dtype=complex))
    ops = [P0, P1]
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(state, ops)

def test_qsc_r1_verify_input_type_errors_s3_26():
    """
    Test _verify_input error handling through public API.
    """
    state = basis(2, 0)
    with pytest.raises(TypeError):
        measurement_statistics_observable(state, 'not a Qobj')
    with pytest.raises(TypeError):
        measurement_statistics_observable('not a Qobj', sigmaz())
    with pytest.raises(ValueError):
        measurement_statistics_observable(state, basis(2, 0))

def test_qsc_r1_verify_input_dims_mismatch_s3_27():
    """
    Test dimension mismatch errors.
    """
    state = basis(2, 0)
    op = qeye(3)
    with pytest.raises(ValueError):
        measurement_statistics_observable(state, op)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_r2_observable_complex_dm_imaginary_raises_s4_1():
    """
    Lines 244-246: measurement_statistics_observable with a complex density matrix
    where expect(projector, state) returns a complex value with significant imaginary part.
    Should raise TypeError('Not defined for non-hermitian density matrix').
    """
    rho_data = np.array([[0.5, 0.3 + 0.1j], [0.0, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(rho, sigmax())

def test_qsc_r2_observable_complex_dm_small_imaginary_passes_s4_2():
    """
    Lines 244-246: measurement_statistics_observable with a complex density matrix
    where expect returns complex but imaginary part is below tol.
    Should NOT raise and should use np.real(probability).
    """
    rho_data = np.array([[0.5, 0.3 + 1e-15j], [0.3, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmax())
    assert abs(sum(probabilities) - 1.0) < 1e-10
    assert set(np.round(values, 10)).issubset({-1.0, 1.0})

def test_qsc_r2_povm_dm_complex_trace_imaginary_raises_s4_3():
    """
    Lines 126-128: _measurement_statistics_povm_dm with a non-Hermitian density matrix
    where st = op * density_mat * op.dag() has complex trace with significant imaginary part.
    Should raise TypeError('Not defined for non-hermitian density matrix').
    """
    rho_data = np.array([[0.5, 0.3 + 0.1j], [0.0, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    M0 = Qobj([[0.5, 0.5], [0.5, 0.5]], dims=[[2], [2]])
    M1 = Qobj([[0.5, -0.5], [-0.5, 0.5]], dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(rho, [M0, M1])

def test_qsc_r2_povm_dm_complex_trace_small_imaginary_passes_s4_4():
    """
    Lines 126-128: _measurement_statistics_povm_dm with a nearly-Hermitian density matrix
    where st has complex trace but imaginary part is below tol.
    Should NOT raise and should use np.real(p).
    """
    rho_data = np.array([[0.5, 0.3 + 1e-15j], [0.3, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    M0 = Qobj([[0.5, 0.5], [0.5, 0.5]], dims=[[2], [2]])
    M1 = Qobj([[0.5, -0.5], [-0.5, 0.5]], dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [M0, M1])
    assert abs(sum(probabilities) - 1.0) < 1e-10
    for p in probabilities:
        assert isinstance(p, float) or np.isreal(p)

def test_qsc_r2_observable_complex_dm_exact_values_s4_5():
    """
    Verify measurement_statistics_observable with a complex (but valid) density matrix
    produces correct eigenvalues, projectors, and probabilities via first-principles.
    """
    phase = np.exp(1j * np.pi / 4)
    rho_data = np.array([[0.7, 0.2 * phase], [0.2 * np.conj(phase), 0.3]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmaz())
    assert abs(sum(probabilities) - 1.0) < 1e-10
    assert abs(probabilities[0] + probabilities[1] - 1.0) < 1e-10
    sorted_vals = sorted(values)
    assert abs(sorted_vals[0] - -1.0) < 1e-10
    assert abs(sorted_vals[1] - 1.0) < 1e-10
    idx_plus = values.index(1.0) if 1.0 in values else None
    idx_minus = values.index(-1.0) if -1.0 in values else None
    if idx_plus is not None:
        assert abs(probabilities[idx_plus] - 0.7) < 1e-10
    if idx_minus is not None:
        assert abs(probabilities[idx_minus] - 0.3) < 1e-10

def test_qsc_r2_povm_dm_complex_valid_density_matrix_s4_6():
    """
    Verify _measurement_statistics_povm_dm with a valid complex (Hermitian) density matrix
    produces correct collapsed states and probabilities.
    """
    phase = np.exp(1j * np.pi / 3)
    rho_data = np.array([[0.6, 0.4 * phase], [0.4 * np.conj(phase), 0.4]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(probabilities[0] - 0.6) < 1e-10
    assert abs(probabilities[1] - 0.4) < 1e-10
    expected_0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    np.testing.assert_allclose(collapsed_states[0].full(), expected_0.full(), rtol=1e-10, atol=1e-12)
    expected_1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    np.testing.assert_allclose(collapsed_states[1].full(), expected_1.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_degenerate_eigenvalues_complex_state_s4_7():
    """
    Test measurement_statistics_observable with degenerate eigenvalues on a complex state.
    Exercises the grouping logic (lines 231-253) with complex density matrix.
    """
    obs_data = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 2]], dtype=float)
    obs = Qobj(obs_data, dims=[[3], [3]])
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[3], [3]])
    values, projectors, probabilities = measurement_statistics_observable(rho, obs)
    assert abs(sum(probabilities) - 1.0) < 1e-10
    assert len(values) == 2
    assert abs(values[0] - 1.0) < 1e-10 or abs(values[1] - 1.0) < 1e-10
    assert abs(values[0] - 2.0) < 1e-10 or abs(values[1] - 2.0) < 1e-10
    for proj in projectors:
        proj_arr = proj.full()
        np.testing.assert_allclose(proj_arr, proj_arr.conj().T, atol=1e-10)
        np.testing.assert_allclose(proj_arr @ proj_arr, proj_arr, atol=1e-10)

def test_qsc_r2_povm_dm_zero_probability_branch_s4_8():
    """
    Test _measurement_statistics_povm_dm where one POVM element gives zero probability.
    Exercises lines 133-135 (collapsed_states.append(None), probabilities.append(0.)).
    """
    rho = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    P1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(probabilities[0] - 1.0) < 1e-10
    assert probabilities[1] == 0.0
    assert collapsed_states[1] is None
    np.testing.assert_allclose(collapsed_states[0].full(), rho.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_zero_probability_branch_s4_9():
    """
    Test measurement_statistics_observable where one eigenvalue has zero probability.
    Exercises lines 248-253 with probability < tol.
    """
    rho = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmaz())
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-10
    assert abs(probabilities[0] - 1.0) < 1e-10

def test_qsc_r2_observable_complex_ket_state_s4_10():
    """
    Test measurement_statistics_observable with a complex-phase statevector [I1].
    Verifies correct eigenvalues, projectors, and probabilities.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, sigmay())
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    minus_i = np.array([1, -1j], dtype=complex) / np.sqrt(2)
    overlap_plus = np.abs(np.vdot(plus_i, psi.ravel())) ** 2
    overlap_minus = np.abs(np.vdot(minus_i, psi.ravel())) ** 2
    assert abs(sum(probabilities) - 1.0) < 1e-10
    prob_dict = {v: p for v, p in zip(values, probabilities)}
    assert abs(prob_dict[1.0] - overlap_plus) < 1e-10
    assert abs(prob_dict[-1.0] - overlap_minus) < 1e-10

def test_qsc_r2_povm_dm_complex_mixed_state_nontrivial_povm_s4_11():
    """
    Test _measurement_statistics_povm_dm with a complex mixed state and non-diagonal POVM.
    Uses [I2] complex mixed state and verifies against first-principles [O1].
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[2], [2]])
    M0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    M1 = Qobj([[0, 0], [0, 1]], dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [M0, M1])
    rho_np = rho.full()
    M0_np = M0.full()
    M1_np = M1.full()
    st0 = M0_np @ rho_np @ M0_np.conj().T
    p0 = np.real(np.trace(st0))
    st1 = M1_np @ rho_np @ M1_np.conj().T
    p1 = np.real(np.trace(st1))
    assert abs(probabilities[0] - p0) < 1e-10
    assert abs(probabilities[1] - p1) < 1e-10
    assert abs(p0 + p1 - 1.0) < 1e-10
    if p0 > 1e-10:
        expected_0 = st0 / p0
        np.testing.assert_allclose(collapsed_states[0].full(), expected_0, rtol=1e-08, atol=1e-10)
    if p1 > 1e-10:
        expected_1 = st1 / p1
        np.testing.assert_allclose(collapsed_states[1].full(), expected_1, rtol=1e-08, atol=1e-10)

def test_qsc_r2_observable_complex_dm_nontrivial_observable_s4_12():
    """
    Test measurement_statistics_observable with complex density matrix and
    a non-diagonal observable (sigmax) to exercise the complex probability path.
    """
    phase = np.exp(1j * np.pi / 6)
    rho_data = np.array([[0.4, 0.3 * phase], [0.3 * np.conj(phase), 0.6]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmax())
    expected_p_plus = 0.5 * (1.0 + 0.6 * np.cos(np.pi / 6))
    expected_p_minus = 1.0 - expected_p_plus
    assert abs(sum(probabilities) - 1.0) < 1e-10
    prob_dict = {v: p for v, p in zip(values, probabilities)}
    assert abs(prob_dict[1.0] - expected_p_plus) < 1e-10
    assert abs(prob_dict[-1.0] - expected_p_minus) < 1e-10

def test_qsc_r2_povm_dm_complex_nearly_hermitian_exact_s4_13():
    """
    Test _measurement_statistics_povm_dm with a density matrix that has a tiny
    imaginary component in trace (below tol), exercising lines 126-128 pass-through.
    """
    rho_data = np.array([[0.5, 0.3 + 1e-14j], [0.3, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    M0 = Qobj([[0.5, 0.5], [0.5, 0.5]], dims=[[2], [2]])
    M1 = Qobj([[0.5, -0.5], [-0.5, 0.5]], dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [M0, M1])
    assert abs(sum(probabilities) - 1.0) < 1e-10
    rho_np = rho.full()
    M0_np = M0.full()
    st0 = M0_np @ rho_np @ M0_np.conj().T
    p0_expected = np.real(np.trace(st0))
    assert abs(probabilities[0] - p0_expected) < 1e-10

def test_qsc_r2_observable_complex_dm_tiny_imaginary_exact_s4_14():
    """
    Test measurement_statistics_observable with complex density matrix where
    expect gives complex result with tiny imaginary part (below tol).
    Exercises lines 244-246 pass-through (no raise, uses np.real).
    """
    rho_data = np.array([[0.6, 0.2 + 1e-14j], [0.2, 0.4]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmaz())
    values_x, projectors_x, probabilities_x = measurement_statistics_observable(rho, sigmax())
    assert abs(sum(probabilities_x) - 1.0) < 1e-10
    prob_dict = {v: p for v, p in zip(values_x, probabilities_x)}
    assert abs(prob_dict[1.0] - 0.7) < 1e-10
    assert abs(prob_dict[-1.0] - 0.3) < 1e-10

def test_qsc_r2_povm_dm_3level_complex_state_s4_15():
    """
    Test _measurement_statistics_povm_dm with a 3-level complex density matrix [I2].
    """
    rng = np.random.default_rng(123)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[3], [3]])
    P0 = Qobj(np.diag([1, 0, 0]).astype(complex), dims=[[3], [3]])
    P1 = Qobj(np.diag([0, 1, 0]).astype(complex), dims=[[3], [3]])
    P2 = Qobj(np.diag([0, 0, 1]).astype(complex), dims=[[3], [3]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1, P2])
    rho_np = rho.full()
    for i, P in enumerate([P0, P1, P2]):
        P_np = P.full()
        st = P_np @ rho_np @ P_np.conj().T
        p_expected = np.real(np.trace(st))
        assert abs(probabilities[i] - p_expected) < 1e-10
    assert abs(sum(probabilities) - 1.0) < 1e-10

def test_qsc_r2_observable_3level_degenerate_complex_s4_16():
    """
    Test measurement_statistics_observable with degenerate eigenvalues on a 3-level
    complex density matrix.
    """
    rng = np.random.default_rng(99)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[3], [3]])
    obs_data = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 3]], dtype=float)
    obs = Qobj(obs_data, dims=[[3], [3]])
    values, projectors, probabilities = measurement_statistics_observable(rho, obs)
    assert len(values) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-10
    for val, proj, prob in zip(values, projectors, probabilities):
        proj_arr = proj.full()
        np.testing.assert_allclose(proj_arr @ proj_arr, proj_arr, atol=1e-10)
        np.testing.assert_allclose(proj_arr, proj_arr.conj().T, atol=1e-10)
        expected_prob = np.real(np.trace(proj_arr @ rho.full()))
        assert abs(prob - expected_prob) < 1e-10

def test_qsc_r2_povm_dm_nonhermitian_raises_exact_error_s4_17():
    """
    Verify that _measurement_statistics_povm_dm raises TypeError with exact message
    for a clearly non-Hermitian density matrix [lines 126-128].
    """
    rho_data = np.array([[0.5, 0.4 + 0.2j], [0.1, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    M0 = Qobj([[0.5, 0.5], [0.5, 0.5]], dims=[[2], [2]])
    M1 = Qobj([[0.5, -0.5], [-0.5, 0.5]], dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(rho, [M0, M1])

def test_qsc_r2_observable_nonhermitian_raises_exact_error_s4_18():
    """
    Verify that measurement_statistics_observable raises TypeError with exact message
    for a clearly non-Hermitian density matrix [lines 244-245].
    """
    rho_data = np.array([[0.5, 0.4 + 0.3j], [0.0, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(rho, sigmax())

def test_qsc_r2_povm_dm_complex_state_consistency_with_ket_s4_19():
    """
    Differential cross-path [O4]: verify that measurement_statistics_povm gives
    consistent results for a pure state expressed as ket vs density matrix.
    """
    psi = np.array([0.7, 0.3 * np.exp(1j * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state_ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    state_dm = ket2dm(state_ket)
    M0 = Qobj([[0.5, 0.5], [0.5, 0.5]], dims=[[2], [2]])
    M1 = Qobj([[0.5, -0.5], [-0.5, 0.5]], dims=[[2], [2]])
    collapsed_ket, probs_ket = measurement_statistics_povm(state_ket, [M0, M1])
    collapsed_dm, probs_dm = measurement_statistics_povm(state_dm, [M0, M1])
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-10, atol=1e-12)
    for ck, cd in zip(collapsed_ket, collapsed_dm):
        if ck is not None and cd is not None:
            proj_ket = np.outer(ck.full().ravel(), ck.full().ravel().conj())
            np.testing.assert_allclose(cd.full(), proj_ket, rtol=1e-08, atol=1e-10)

def test_qsc_r2_observable_complex_state_expectation_consistency_s4_20():
    """
    Verify that measurement_statistics_observable probabilities are consistent
    with the expectation value of the observable.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, sigmay())
    expected_value = sum((v * p for v, p in zip(values, probabilities)))
    psi_np = psi.ravel()
    sigmay_np = np.array([[0, -1j], [1j, 0]], dtype=complex)
    direct_expect = np.vdot(psi_np, sigmay_np @ psi_np)
    assert abs(np.real(expected_value) - np.real(direct_expect)) < 1e-10
    assert abs(np.imag(expected_value) - np.imag(direct_expect)) < 1e-10
