# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _ket_state():
    return (basis(2, 0) + 1j * basis(2, 1)).unit()

def _dm_state():
    psi = _ket_state()
    return psi.proj()

def _bell_ket():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _bell_dm():
    return _bell_ket().proj()

def test_measurement_statistics_observable_ket_sigmaz_s0_1():
    psi = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(vals) == len(projs) == len(probs) == 1
    assert np.isclose(vals[0], 1.0, atol=1e-12)
    assert np.isclose(probs[0], 1.0, atol=1e-12)
    assert np.allclose(projs[0].full(), basis(2, 0).proj().full(), atol=1e-12)

def test_measurement_statistics_observable_ket_superposition_s0_2():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(vals) == 2
    assert np.allclose(sorted(vals), [-1.0, 1.0], atol=1e-12)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)
    total = projs[0] + projs[1]
    assert np.allclose(total.full(), qeye(2).full(), atol=1e-12)
    assert np.isclose((projs[0] * projs[1]).tr(), 0.0, atol=1e-12)

def test_measurement_statistics_observable_dm_s0_3():
    rho = _dm_state()
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    assert len(vals) == 2
    assert np.allclose(sorted(vals), [-1.0, 1.0], atol=1e-12)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)

def test_measurement_statistics_observable_zero_probability_omitted_s0_4():
    psi = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(vals) == 1
    assert np.isclose(vals[0], 1.0, atol=1e-12)
    assert np.isclose(probs[0], 1.0, atol=1e-12)

def test_measurement_statistics_observable_composite_s0_5():
    psi = _bell_ket()
    op = tensor(sigmaz(), sigmaz())
    vals, projs, probs = measurement_statistics_observable(psi, op)
    assert len(vals) == 1
    assert np.isclose(vals[0], 1.0, atol=1e-12)
    assert np.isclose(probs[0], 1.0, atol=1e-12)

def test_measurement_statistics_observable_invalid_op_type_s0_6():
    psi = basis(2, 0)
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(2))

def test_measurement_statistics_observable_invalid_state_type_s0_7():
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.array([1, 0]), sigmaz())

def test_measurement_statistics_observable_dim_mismatch_ket_s0_8():
    psi = basis(3, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, sigmaz())

def test_measurement_statistics_observable_dim_mismatch_dm_s0_9():
    rho = basis(3, 0).proj()
    with pytest.raises(ValueError):
        measurement_statistics_observable(rho, sigmaz())

def test_measurement_statistics_observable_non_operator_s0_10():
    psi = basis(2, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, basis(2, 0))

def test_measurement_statistics_povm_ket_computational_s0_11():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert len(states) == len(probs) == 2
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)
    assert np.allclose(states[0].full(), basis(2, 0).full(), atol=1e-12)
    assert np.allclose(states[1].full(), basis(2, 1).full(), atol=1e-12)

def test_measurement_statistics_povm_dm_computational_s0_12():
    rho = _dm_state()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert len(states) == len(probs) == 2
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)
    assert np.allclose(states[0].full(), basis(2, 0).proj().full(), atol=1e-12)
    assert np.allclose(states[1].full(), basis(2, 1).proj().full(), atol=1e-12)

def test_measurement_statistics_povm_ket_operators_s0_13():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.allclose(states[0].full(), basis(2, 0).full(), atol=1e-12)
    assert np.allclose(states[1].full(), basis(2, 1).full(), atol=1e-12)

def test_measurement_statistics_povm_zero_probability_s0_14():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert np.isclose(probs[0], 1.0, atol=1e-12)
    assert np.isclose(probs[1], 0.0, atol=1e-12)
    assert states[1] is None

def test_measurement_statistics_povm_zero_probability_dm_s0_15():
    rho = basis(2, 0).proj()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert np.isclose(probs[0], 1.0, atol=1e-12)
    assert np.isclose(probs[1], 0.0, atol=1e-12)
    assert states[1] is None

def test_measurement_statistics_povm_not_sum_to_identity_s0_16():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_measurement_statistics_povm_dim_mismatch_s0_17():
    psi = basis(3, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_measurement_statistics_povm_composite_s0_18():
    psi = _bell_ket()
    ops = [tensor(basis(2, 0).proj(), qeye(2)), tensor(basis(2, 1).proj(), qeye(2))]
    states, probs = measurement_statistics_povm(psi, ops)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)

def test_measure_observable_ket_deterministic_s0_19():
    np.random.seed(42)
    psi = basis(2, 0)
    val, state = measure_observable(psi, sigmaz())
    assert np.isclose(val, 1.0, atol=1e-12)
    assert np.allclose(state.full(), basis(2, 0).full(), atol=1e-12)

def test_measure_observable_dm_deterministic_s0_20():
    np.random.seed(42)
    rho = basis(2, 0).proj()
    val, state = measure_observable(rho, sigmaz())
    assert np.isclose(val, 1.0, atol=1e-12)
    assert np.allclose(state.full(), basis(2, 0).proj().full(), atol=1e-12)

def test_measure_observable_ket_superposition_statistics_s0_21():
    np.random.seed(42)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    results = []
    for _ in range(200):
        val, state = measure_observable(psi, sigmaz())
        results.append(val)
        assert np.isclose(expect(sigmaz(), state), val, atol=1e-10)
    results = np.array(results)
    assert set(np.round(results, 6)).issubset({-1.0, 1.0})
    assert 0.35 < np.mean(results == 1.0) < 0.65

def test_measure_observable_dm_superposition_statistics_s0_22():
    np.random.seed(42)
    rho = _dm_state()
    results = []
    for _ in range(200):
        val, state = measure_observable(rho, sigmaz())
        results.append(val)
        assert np.isclose(expect(sigmaz(), state), val, atol=1e-10)
    results = np.array(results)
    assert 0.35 < np.mean(results == 1.0) < 0.65

def test_measure_observable_invalid_s0_23():
    with pytest.raises(TypeError):
        measure_observable(basis(2, 0), np.eye(2))

def test_measure_povm_ket_deterministic_s0_24():
    np.random.seed(42)
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx == 0
    assert np.allclose(state.full(), basis(2, 0).full(), atol=1e-12)

def test_measure_povm_dm_deterministic_s0_25():
    np.random.seed(42)
    rho = basis(2, 0).proj()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx == 0
    assert np.allclose(state.full(), basis(2, 0).proj().full(), atol=1e-12)

def test_measure_povm_superposition_statistics_s0_26():
    np.random.seed(42)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    counts = [0, 0]
    for _ in range(200):
        idx, state = measure_povm(psi, ops)
        counts[idx] += 1
        assert np.allclose(state.full(), basis(2, idx).full(), atol=1e-12)
    assert 0.35 < counts[0] / 200 < 0.65

def test_measure_povm_invalid_s0_27():
    with pytest.raises(ValueError):
        measure_povm(basis(2, 0), [basis(2, 0).proj()])

def test_measurement_statistics_dispatch_observable_s0_28():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics(psi, sigmaz())
    assert len(vals) == 2
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)

def test_measurement_statistics_dispatch_povm_s0_29():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics(psi, ops)
    assert len(states) == 2
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)

def test_measure_dispatch_observable_s0_30():
    np.random.seed(42)
    psi = basis(2, 0)
    val, state = measure(psi, sigmaz())
    assert np.isclose(val, 1.0, atol=1e-12)
    assert np.allclose(state.full(), basis(2, 0).full(), atol=1e-12)

def test_measure_dispatch_povm_s0_31():
    np.random.seed(42)
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(psi, ops)
    assert idx == 0
    assert np.allclose(state.full(), basis(2, 0).full(), atol=1e-12)

def test_measurement_statistics_observable_probabilities_sum_to_one_s0_32():
    psi = (basis(2, 0) + 2 * basis(2, 1)).unit()
    for op in [sigmax(), sigmay(), sigmaz()]:
        vals, projs, probs = measurement_statistics_observable(psi, op)
        assert np.isclose(sum(probs), 1.0, atol=1e-12)
        exp_val = sum((p * v for p, v in zip(probs, vals)))
        assert np.isclose(exp_val, expect(op, psi), atol=1e-10)

def test_measurement_statistics_povm_probabilities_sum_to_one_s0_33():
    psi = (basis(2, 0) + 2 * basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)

def test_measurement_statistics_observable_tol_parameter_s0_34():
    op = Qobj(np.diag([1.0, 1.0 + 1e-10, -1.0]))
    psi = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    vals, projs, probs = measurement_statistics_observable(psi, op, tol=1e-06)
    assert len(vals) == 2
    assert np.isclose(sum(probs), 1.0, atol=1e-12)

def test_measurement_statistics_povm_tol_parameter_s0_35():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-06)
    assert np.isclose(probs[0], 1.0, atol=1e-12)
    assert np.isclose(probs[1], 0.0, atol=1e-12)
    assert states[1] is None

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _ket_state_s1():
    return (basis(2, 0) + 1j * basis(2, 1)).unit()

def _dm_state_s1():
    psi = _ket_state_s1()
    return psi.proj()

def _bell_ket_s1():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _bell_dm_s1():
    return _bell_ket_s1().proj()

def test_measurement_statistics_observable_degenerate_s1_1():
    op = Qobj(np.diag([1.0, 1.0, -1.0, -1.0]), dims=[[2, 2], [2, 2]])
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    vals, projs, probs = measurement_statistics_observable(psi, op)
    assert len(vals) == 2
    assert np.allclose(sorted(vals), [-1.0, 1.0], atol=1e-12)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    for p in projs:
        assert np.isclose(p.tr(), 2.0, atol=1e-12)

def test_measurement_statistics_povm_invalid_op_type_s1_2():
    psi = basis(2, 0)
    with pytest.raises((TypeError, AttributeError, ValueError)):
        measurement_statistics_povm(psi, [np.eye(2)])

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _ket_state_s2():
    return (basis(2, 0) + 1j * basis(2, 1)).unit()

def _dm_state_s2():
    psi = _ket_state_s2()
    return psi.proj()

def _bell_ket_s2():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _bell_dm_s2():
    return _bell_ket_s2().proj()

def test_measurement_statistics_observable_ket_real_probabilities_s2_1():
    """Cover the np.iscomplexobj(probability) branch with real-valued
    probabilities (lines 243-246) for a ket state and Hermitian observable."""
    state = _ket_state_s2()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    for p in probabilities:
        assert not np.iscomplexobj(p) or np.imag(p) == 0
        assert np.isreal(p)
        assert p >= 0
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 0.5, atol=1e-12)
    assert np.isclose(probabilities[1], 0.5, atol=1e-12)
    total = sum(projectors)
    assert np.allclose(total.full(), qeye(2).full(), atol=1e-12)
    for proj in projectors:
        assert proj.isherm
        assert np.allclose((proj * proj).full(), proj.full(), atol=1e-12)
    assert np.allclose(sorted(values), [-1.0, 1.0], atol=1e-12)

def test_measurement_statistics_observable_dm_real_probabilities_s2_2():
    """Cover the complex-probability branch for a density matrix input."""
    state = _dm_state_s2()
    op = sigmax()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    for p in probabilities:
        assert np.isreal(p)
        assert p >= 0
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 0.5, atol=1e-12)
    assert np.isclose(probabilities[1], 0.5, atol=1e-12)
    assert np.allclose(sorted(values), [-1.0, 1.0], atol=1e-12)

def test_measurement_statistics_observable_degenerate_eigenvalues_s2_3():
    """Degenerate eigenvalues are grouped; probabilities still sum to 1."""
    state = _bell_ket_s2()
    op = tensor(qeye(2), sigmaz())
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    assert np.allclose(sorted(values), [-1.0, 1.0], atol=1e-12)
    for p in probabilities:
        assert np.isclose(p, 0.5, atol=1e-12)

def test_measurement_statistics_observable_zero_probability_filtered_s2_4():
    """Eigenstates with probability below tol are excluded from results."""
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert len(projectors) == 1
    assert len(probabilities) == 1
    assert np.isclose(values[0], 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 1.0, atol=1e-12)

def test_measurement_statistics_povm_dm_real_probabilities_s2_5():
    """Cover the complex-probability branch in _measurement_statistics_povm_dm
    (lines 125-128) using a density matrix and a POVM."""
    state = _dm_state_s2()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert len(collapsed_states) == 2
    assert len(probabilities) == 2
    for p in probabilities:
        assert np.isreal(p)
        assert p >= 0
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 0.5, atol=1e-12)
    assert np.isclose(probabilities[1], 0.5, atol=1e-12)
    for st in collapsed_states:
        assert st is not None
        assert np.isclose(st.tr(), 1.0, atol=1e-12)
        assert st.isherm

def test_measurement_statistics_povm_dm_zero_probability_s2_6():
    """POVM outcome with zero probability yields None and probability 0."""
    state = basis(2, 0).proj()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert np.isclose(probabilities[0], 1.0, atol=1e-12)
    assert np.isclose(probabilities[1], 0.0, atol=1e-12)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None

def test_verify_input_rejects_non_ket_non_operator_state_s2_7():
    """Cover line 36: state must be a ket or a density matrix."""
    op = sigmaz()
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(bra, op)

def test_verify_input_rejects_non_qobj_operator_s2_8():
    """TypeError when op is not a Qobj."""
    state = _ket_state_s2()
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(state, np.eye(2))

def test_verify_input_rejects_non_qobj_state_s2_9():
    """TypeError when state is not a Qobj."""
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([1, 0]), op)

def test_verify_input_rejects_incompatible_ket_dims_s2_10():
    """ValueError when ket state dims are incompatible with operator dims."""
    state = basis(3, 0)
    op = sigmaz()
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        measurement_statistics_observable(state, op)

def test_verify_input_rejects_incompatible_dm_dims_s2_11():
    """ValueError when density matrix dims do not match operator dims."""
    state = basis(3, 0).proj()
    op = sigmaz()
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(state, op)

def test_measure_observable_returns_eigenvalue_and_collapsed_state_s2_12():
    """measure_observable returns a valid eigenvalue and normalized state."""
    state = _ket_state_s2()
    op = sigmaz()
    value, collapsed = measure_observable(state, op)
    assert np.isclose(abs(value), 1.0, atol=1e-12)
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    assert np.allclose((op * collapsed).full(), (value * collapsed).full(), atol=1e-12)

def test_measurement_statistics_dispatch_observable_and_povm_s2_13():
    """measurement_statistics dispatches correctly for observable and POVM."""
    state = _ket_state_s2()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics(state, op)
    assert len(values) == 2
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed_states, probabilities = measurement_statistics(state, ops)
    assert len(collapsed_states) == 2
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)

def test_measure_dispatch_observable_and_povm_s2_14():
    """measure dispatches correctly for observable and POVM."""
    state = _ket_state_s2()
    op = sigmaz()
    value, collapsed = measure(state, op)
    assert np.isclose(abs(value), 1.0, atol=1e-12)
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, collapsed = measure(state, ops)
    assert idx in (0, 1)
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _ket_state_s3():
    return (basis(2, 0) + 1j * basis(2, 1)).unit()

def _dm_state_s3():
    psi = _ket_state_s3()
    return psi.proj()

def _bell_ket_s3():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _bell_dm_s3():
    return _bell_ket_s3().proj()

def test_measurement_statistics_observable_hermitian_dm_real_probabilities_s3_1():
    """Cover the complex-probability branch with a valid Hermitian density matrix."""
    dm = _dm_state_s3()
    values, projectors, probabilities = measurement_statistics_observable(dm, sigmaz())
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert np.allclose(sorted(values), [-1.0, 1.0])
    assert np.allclose(probabilities, [0.5, 0.5])
    assert np.isclose(sum(probabilities), 1.0)
    total = projectors[0] + projectors[1]
    assert np.allclose(total.full(), qeye(2).full())
    assert np.isclose((projectors[0] * projectors[1]).tr(), 0.0)

def test_measurement_statistics_observable_ket_complex_probability_branch_s3_2():
    """Ket input also exercises the complex probability conversion branch."""
    ket = _ket_state_s3()
    values, projectors, probabilities = measurement_statistics_observable(ket, sigmax())
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert np.allclose(sorted(values), [-1.0, 1.0])
    assert np.isclose(sum(probabilities), 1.0)
    assert np.allclose(probabilities, [0.5, 0.5])
    assert np.isclose(expect(sigmax(), ket), 0.0)

def test_measurement_statistics_observable_degenerate_eigenvalues_grouped_s3_3():
    """Degenerate eigenvalues are grouped into a single projector."""
    op = 2.0 * qeye(2)
    values, projectors, probabilities = measurement_statistics_observable(_ket_state_s3(), op)
    assert len(values) == 1
    assert len(projectors) == 1
    assert len(probabilities) == 1
    assert np.isclose(values[0], 2.0)
    assert np.isclose(probabilities[0], 1.0)
    assert np.allclose(projectors[0].full(), qeye(2).full())

def test_measurement_statistics_observable_non_hermitian_dm_raises_s3_4():
    """A non-Hermitian density matrix with imaginary trace contribution raises TypeError."""
    bad_dm = Qobj(np.array([[0.5, 0.0], [0.0, 0.5 + 0.5j]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(bad_dm, sigmaz())

def test_measurement_statistics_povm_dm_complex_probability_branch_s3_5():
    """Cover the complex probability branch in _measurement_statistics_povm_dm."""
    dm = _dm_state_s3()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed, probabilities = measurement_statistics_povm(dm, ops)
    assert len(collapsed) == 2
    assert len(probabilities) == 2
    assert np.allclose(probabilities, [0.5, 0.5])
    assert np.isclose(sum(probabilities), 1.0)
    for state, p in zip(collapsed, probabilities):
        assert state is not None
        assert np.isclose(state.tr(), 1.0)
        assert np.isclose(p, 0.5)

def test_measurement_statistics_povm_dm_non_hermitian_raises_s3_6():
    """Non-Hermitian density matrix with imaginary trace raises TypeError in POVM path."""
    bad_dm = Qobj(np.array([[0.5, 0.0], [0.0, 0.5 + 0.5j]], dtype=complex), dims=[[2], [2]])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(bad_dm, ops)

def test_measure_observable_returns_eigenvalue_and_collapsed_state_s3_7():
    """measure_observable returns a valid eigenvalue and normalized collapsed state."""
    ket = _ket_state_s3()
    value, state = measure_observable(ket, sigmaz())
    assert value in (-1.0, 1.0)
    assert np.isclose(state.norm(), 1.0)
    assert np.isclose(expect(sigmaz(), state), value)

def test_measure_povm_returns_index_and_collapsed_state_s3_8():
    """measure_povm returns a valid outcome index and normalized collapsed state."""
    ket = _ket_state_s3()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    index, state = measure_povm(ket, ops)
    assert index in (0, 1)
    assert np.isclose(state.norm(), 1.0)
    expected = basis(2, index)
    assert np.isclose(abs(expected.overlap(state)), 1.0)

def test_measurement_statistics_dispatch_observable_and_povm_s3_9():
    """measurement_statistics dispatches correctly for observable and POVM inputs."""
    ket = _ket_state_s3()
    values, projectors, probabilities = measurement_statistics(ket, sigmaz())
    assert len(values) == 2
    assert np.isclose(sum(probabilities), 1.0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics(ket, ops)
    assert len(states) == 2
    assert np.isclose(sum(probs), 1.0)

def test_measure_dispatch_observable_and_povm_s3_10():
    """measure dispatches correctly for observable and POVM inputs."""
    ket = _ket_state_s3()
    value, state = measure(ket, sigmaz())
    assert value in (-1.0, 1.0)
    assert np.isclose(state.norm(), 1.0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    index, state = measure(ket, ops)
    assert index in (0, 1)
    assert np.isclose(state.norm(), 1.0)
