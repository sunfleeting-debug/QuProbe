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

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _rand_complex_state(d, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _rand_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def _povm_from_unitary(U):
    """Build a rank-1 POVM from the rows of a unitary: E_i = |u_i><u_i|."""
    d = U.shape[0]
    return [Qobj(np.outer(U[i], U[i].conj()), dims=[[d], [d]]) for i in range(d)]

def test_qsc_noobs_r1_verify_input_contracts_s4_1():
    from qutip.measurement import _verify_input
    ket = _rand_complex_state(2, seed=1)
    dm = _rand_dm(2, seed=2)
    op = sigmaz()
    assert _verify_input(op, ket) is None
    assert _verify_input(op, dm) is None
    with pytest.raises(TypeError):
        _verify_input(np.eye(2), ket)
    with pytest.raises(TypeError):
        _verify_input(op, np.array([1, 0]))
    with pytest.raises(ValueError):
        _verify_input(ket, ket)
    bra = ket.dag()
    with pytest.raises(ValueError):
        _verify_input(op, bra)
    ket3 = _rand_complex_state(3, seed=3)
    with pytest.raises(ValueError):
        _verify_input(op, ket3)
    dm3 = _rand_dm(3, seed=4)
    with pytest.raises(ValueError):
        _verify_input(op, dm3)

def test_qsc_noobs_r1_povm_statistics_ket_complex_s4_2():
    d = 3
    psi = _rand_complex_state(d, seed=11)
    U = _rand_unitary(d, seed=12)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    expected_probs = np.array([abs(np.vdot(U[i], psi_np)) ** 2 for i in range(d)])
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for i, st in enumerate(states):
        if probs[i] > 1e-12:
            assert st is not None
            np.testing.assert_allclose(st.norm(), 1.0, rtol=1e-06, atol=1e-07)
            ref = U[i] / np.linalg.norm(U[i])
            v = st.full().ravel()
            np.testing.assert_allclose(np.outer(v, v.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_statistics_dm_complex_s4_3():
    d = 3
    rho = _rand_dm(d, seed=21)
    U = _rand_unitary(d, seed=22)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    expected_probs = np.array([np.real(np.trace(np.outer(U[i], U[i].conj()) @ rho_np)) for i in range(d)])
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for i, st in enumerate(states):
        if probs[i] > 1e-12:
            assert st is not None
            np.testing.assert_allclose(st.tr(), 1.0, rtol=1e-06, atol=1e-07)
            evals = np.linalg.eigvalsh(st.full())
            assert np.min(evals) > -1e-07

def test_qsc_noobs_r1_povm_ket_operators_input_s4_4():
    """POVM given as kets (rank-1 operators) should be converted via op*op.dag()."""
    d = 2
    psi = _rand_complex_state(d, seed=31)
    U = _rand_unitary(d, seed=32)
    ket_ops = [Qobj(U[i].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    states, probs = measurement_statistics_povm(psi, ket_ops)
    psi_np = psi.full().ravel()
    expected = np.array([abs(np.vdot(U[i], psi_np)) ** 2 for i in range(d)])
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_not_sum_to_identity_raises_s4_5():
    d = 2
    psi = _rand_complex_state(d, seed=41)
    ops = [basis(2, 0).proj(), basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r1_povm_zero_probability_handled_s4_6():
    d = 2
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[0] is not None
    assert states[1] is None

def test_qsc_noobs_r1_observable_statistics_complex_ket_s4_7():
    d = 3
    psi = _rand_complex_state(d, seed=51)
    H = _rand_hermitian(d, seed=52)
    values, projectors, probs = measurement_statistics_observable(psi, H)
    evals, evecs = H.eigenstates()
    psi_np = psi.full().ravel()
    expected_probs = np.array([abs(np.vdot(evecs[i].full().ravel(), psi_np)) ** 2 for i in range(d)])
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, evals, rtol=1e-06, atol=1e-07)
    P_sum = sum((P.full() for P in projectors))
    np.testing.assert_allclose(P_sum, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_observable_statistics_complex_dm_s4_8():
    d = 3
    rho = _rand_dm(d, seed=61)
    H = _rand_hermitian(d, seed=62)
    values, projectors, probs = measurement_statistics_observable(rho, H)
    evals, evecs = H.eigenstates()
    rho_np = rho.full()
    expected_probs = np.array([np.real(np.vdot(evecs[i].full().ravel(), rho_np @ evecs[i].full().ravel())) for i in range(d)])
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, evals, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_observable_degenerate_eigenvalues_s4_9():
    """Degenerate eigenvalues should be grouped into a single projector."""
    d = 3
    H = Qobj(np.diag([1.0, 1.0, 2.0]), dims=[[3], [3]])
    psi = _rand_complex_state(d, seed=71)
    values, projectors, probs = measurement_statistics_observable(psi, H)
    assert len(values) == 2
    np.testing.assert_allclose(sorted(values), [1.0, 2.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for P, val in zip(projectors, values):
        if abs(val - 1.0) < 1e-06:
            np.testing.assert_allclose(np.trace(P.full()), 2.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_povm_ket_s4_10():
    np.random.seed(42)
    d = 3
    psi = _rand_complex_state(d, seed=111)
    U = _rand_unitary(d, seed=112)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(psi, ops)
    assert 0 <= idx < d
    assert state is not None
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    v = state.full().ravel()
    ref = U[idx] / np.linalg.norm(U[idx])
    np.testing.assert_allclose(np.outer(v, v.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_povm_dm_s4_11():
    np.random.seed(42)
    d = 3
    rho = _rand_dm(d, seed=121)
    U = _rand_unitary(d, seed=122)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(rho, ops)
    assert 0 <= idx < d
    assert state is not None
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_dispatch_measurement_statistics_observable_s4_12():
    d = 3
    psi = _rand_complex_state(d, seed=131)
    H = _rand_hermitian(d, seed=132)
    res_dispatch = measurement_statistics(psi, H)
    res_direct = measurement_statistics_observable(psi, H)
    np.testing.assert_allclose(res_dispatch[0], res_direct[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res_dispatch[2], res_direct[2], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_dispatch_measurement_statistics_povm_s4_13():
    d = 3
    psi = _rand_complex_state(d, seed=141)
    U = _rand_unitary(d, seed=142)
    ops = _povm_from_unitary(U)
    res_dispatch = measurement_statistics(psi, ops)
    res_direct = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(res_dispatch[1], res_direct[1], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_dispatch_measure_povm_s4_14():
    np.random.seed(42)
    d = 3
    psi = _rand_complex_state(d, seed=161)
    U = _rand_unitary(d, seed=162)
    ops = _povm_from_unitary(U)
    idx, state = measure(psi, ops)
    assert 0 <= idx < d
    assert state is not None
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_statistics_unitary_covariance_s4_15():
    """POVM statistics should be invariant under a global unitary conjugation
    of both state and POVM elements."""
    d = 3
    psi = _rand_complex_state(d, seed=171)
    U_povm = _rand_unitary(d, seed=172)
    V = _rand_unitary(d, seed=173)
    ops = _povm_from_unitary(U_povm)
    _, probs_orig = measurement_statistics_povm(psi, ops)
    psi_rot = Qobj(V @ psi.full(), dims=psi.dims)
    ops_rot = [Qobj(V @ op.full() @ V.conj().T, dims=op.dims) for op in ops]
    _, probs_rot = measurement_statistics_povm(psi_rot, ops_rot)
    np.testing.assert_allclose(probs_orig, probs_rot, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_observable_statistics_unitary_covariance_s4_16():
    """Observable measurement statistics should be invariant under unitary
    conjugation of both state and observable."""
    d = 3
    psi = _rand_complex_state(d, seed=181)
    H = _rand_hermitian(d, seed=182)
    V = _rand_unitary(d, seed=183)
    vals_orig, _, probs_orig = measurement_statistics_observable(psi, H)
    psi_rot = Qobj(V @ psi.full(), dims=psi.dims)
    H_rot = Qobj(V @ H.full() @ V.conj().T, dims=H.dims)
    vals_rot, _, probs_rot = measurement_statistics_observable(psi_rot, H_rot)
    np.testing.assert_allclose(sorted(vals_orig), sorted(vals_rot), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(probs_orig), sorted(probs_rot), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_entangled_bell_observable_s4_17():
    """Bell state measured in ZZ basis: perfect correlation."""
    psi = (tensor(basis(2, 0), basis(2, 0)) + np.exp(1j * np.pi / 3) * tensor(basis(2, 1), basis(2, 1))) / np.sqrt(2)
    obs = tensor(sigmaz(), sigmaz())
    values, projectors, probs = measurement_statistics_observable(psi, obs)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for v, p in zip(values, probs):
        if abs(v - 1.0) < 1e-06:
            np.testing.assert_allclose(p, 1.0, rtol=1e-06, atol=1e-07)
        else:
            np.testing.assert_allclose(p, 0.0, atol=1e-07)

def test_qsc_noobs_r1_entangled_bell_povm_s4_18():
    """Bell state measured with computational-basis POVM."""
    psi = (tensor(basis(2, 0), basis(2, 0)) + np.exp(1j * np.pi / 3) * tensor(basis(2, 1), basis(2, 1))) / np.sqrt(2)
    ops = [tensor(basis(2, 0), basis(2, 0)).proj(), tensor(basis(2, 0), basis(2, 1)).proj(), tensor(basis(2, 1), basis(2, 0)).proj(), tensor(basis(2, 1), basis(2, 1)).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], rtol=1e-06, atol=1e-07)
    assert states[0] is not None
    assert states[1] is None
    assert states[2] is None
    assert states[3] is not None

def test_qsc_noobs_r1_povm_non_hermitian_dm_raises_s4_19():
    """A non-Hermitian 'density matrix' should raise TypeError in POVM stats."""
    d = 2
    A = np.array([[0.5, 0.3j], [0.0, 0.5 + 0.2j]], dtype=complex)
    rho = Qobj(A, dims=[[2], [2]])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError):
        measurement_statistics_povm(rho, ops)

def test_qsc_noobs_r1_observable_non_hermitian_dm_raises_s4_20():
    """A non-Hermitian 'density matrix' should raise TypeError in observable stats."""
    d = 2
    A = np.array([[0.5, 0.3j], [0.0, 0.5 + 0.2j]], dtype=complex)
    rho = Qobj(A, dims=[[2], [2]])
    H = sigmaz()
    with pytest.raises(TypeError):
        measurement_statistics_observable(rho, H)

def test_qsc_noobs_r1_povm_tol_filters_small_probabilities_s4_21():
    d = 2
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=0.001)
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[1] is None

def test_qsc_noobs_r1_observable_tol_groups_close_eigenvalues_s4_22():
    """Eigenvalues within tol should be grouped together."""
    d = 2
    H = Qobj(np.diag([1.0, 1.0 + 1e-10]), dims=[[2], [2]])
    psi = _rand_complex_state(d, seed=191)
    values, projectors, probs = measurement_statistics_observable(psi, H, tol=1e-06)
    assert len(values) == 1
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _rand_complex_state_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _rand_dm_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_hermitian_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def _hermitian_eigenvalues(H):
    """Gauge-free eigenvalues of a Hermitian Qobj."""
    return np.linalg.eigvalsh(H.full())

def test_qsc_noobs_r1_measure_observable_ket_s5_1():
    np.random.seed(42)
    d = 3
    psi = _rand_complex_state_s5(d, seed=91)
    H = _rand_hermitian_s5(d, seed=92)
    val, state = measure_observable(psi, H)
    evals = _hermitian_eigenvalues(H)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    residual = H * state - val * state
    np.testing.assert_allclose(residual.full(), 0.0, atol=1e-06)

def test_qsc_noobs_r1_measure_observable_dm_s5_2():
    np.random.seed(42)
    d = 3
    rho = _rand_dm_s5(d, seed=101)
    H = _rand_hermitian_s5(d, seed=102)
    val, state = measure_observable(rho, H)
    evals = _hermitian_eigenvalues(H)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    comm = H * state - state * H
    np.testing.assert_allclose(comm.full(), 0.0, atol=1e-06)

def test_qsc_noobs_r1_dispatch_measure_observable_s5_3():
    np.random.seed(42)
    d = 3
    psi = _rand_complex_state_s5(d, seed=151)
    H = _rand_hermitian_s5(d, seed=152)
    val, state = measure(psi, H)
    evals = _hermitian_eigenvalues(H)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _rand_dm_s6(seed, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_unitary_s6(seed, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _phase_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi, dims=[[2], [1]])

def test_qsc_noobs_r2_povm_dm_real_probability_branch_s6_1():
    """Exercise the `p = np.real(p)` branch (line 128) with a complex-typed
    density matrix whose POVM probabilities are real."""
    rho = _rand_dm_s6(42, d=2)
    assert np.iscomplexobj(rho.full())
    assert np.max(np.abs(np.imag(rho.full()))) > 1e-06
    U = _rand_unitary_s6(7, d=2)
    ops = [Qobj(np.outer(U[:, i], U[:, i].conj()), dims=[[2], [2]]) for i in range(2)]
    states, probs = measurement_statistics_povm(rho, ops)
    for p in probs:
        assert not np.iscomplexobj(p)
        assert p >= 0
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for i, op in enumerate(ops):
        E = op.full().conj().T @ op.full()
        p_ref = np.real(np.trace(E @ rho.full()))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
    for st, p in zip(states, probs):
        if p > 1e-12:
            assert st is not None
            np.testing.assert_allclose(st.tr(), 1.0, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(st.full(), st.full().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_dm_nonhermitian_raises_s6_2():
    """Non-Hermitian density matrix with imaginary trace must raise TypeError."""
    rho = _rand_dm_s6(11, d=2)
    bad = rho.full().copy()
    bad[0, 0] += 0.5j
    bad_q = Qobj(bad, dims=[[2], [2]])
    ops = [Qobj(np.outer(basis(2, i).full().ravel(), basis(2, i).full().ravel().conj()), dims=[[2], [2]]) for i in range(2)]
    with pytest.raises(TypeError):
        measurement_statistics_povm(bad_q, ops)

def test_qsc_noobs_r2_observable_real_probability_branch_s6_3():
    """Exercise the `probability = np.real(probability)` branch (line 246)
    with a complex-typed density matrix and a non-degenerate observable."""
    rho = _rand_dm_s6(42, d=2)
    assert np.iscomplexobj(rho.full())
    assert np.max(np.abs(np.imag(rho.full()))) > 1e-06
    U = _rand_unitary_s6(13, d=2)
    H = U @ np.diag([0.3, 1.7]) @ U.conj().T
    H = 0.5 * (H + H.conj().T)
    op = Qobj(H, dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    for p in probs:
        assert not np.iscomplexobj(p)
        assert p >= 0
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    evals, evecs = np.linalg.eigh(H)
    for val, proj, p in zip(values, projectors, probs):
        idx = int(np.argmin(np.abs(evals - val)))
        np.testing.assert_allclose(val, evals[idx], rtol=1e-06, atol=1e-07)
        v = evecs[:, idx]
        P_ref = np.outer(v, v.conj())
        np.testing.assert_allclose(proj.full(), P_ref, rtol=1e-06, atol=1e-07)
        p_ref = np.real(np.trace(P_ref @ rho.full()))
        np.testing.assert_allclose(p, p_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_nonhermitian_raises_s6_4():
    """Non-Hermitian density matrix with imaginary expectation must raise."""
    rho = _rand_dm_s6(17, d=2)
    bad = rho.full().copy()
    bad[0, 0] += 0.5j
    bad_q = Qobj(bad, dims=[[2], [2]])
    op = Qobj(np.diag([0.3, 1.7]).astype(complex), dims=[[2], [2]])
    with pytest.raises(TypeError):
        measurement_statistics_observable(bad_q, op)

def test_qsc_noobs_r2_observable_ket_vs_dm_consistency_s6_5():
    """Statistics for a pure state ket and its density matrix must agree."""
    psi = _phase_ket()
    rho = Qobj(np.outer(psi.full().ravel(), psi.full().ravel().conj()), dims=[[2], [2]])
    U = _rand_unitary_s6(23, d=2)
    H = U @ np.diag([-0.5, 1.2]) @ U.conj().T
    H = 0.5 * (H + H.conj().T)
    op = Qobj(H, dims=[[2], [2]])
    v_k, p_k, pr_k = measurement_statistics_observable(psi, op)
    v_d, p_d, pr_d = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(v_k, v_d, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pr_k, pr_d, rtol=1e-06, atol=1e-07)
    for Pk, Pd in zip(p_k, p_d):
        np.testing.assert_allclose(Pk.full(), Pd.full(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_ket_vs_dm_consistency_s6_6():
    """POVM statistics for a pure ket and its density matrix must agree."""
    psi = _phase_ket()
    rho = Qobj(np.outer(psi.full().ravel(), psi.full().ravel().conj()), dims=[[2], [2]])
    U = _rand_unitary_s6(29, d=2)
    ops = [Qobj(np.outer(U[:, i], U[:, i].conj()), dims=[[2], [2]]) for i in range(2)]
    st_k, pr_k = measurement_statistics_povm(psi, ops)
    st_d, pr_d = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(pr_k, pr_d, rtol=1e-06, atol=1e-07)
    for sk, sd in zip(st_k, st_d):
        if sk is not None and sd is not None:
            np.testing.assert_allclose(np.outer(sk.full().ravel(), sk.full().ravel().conj()), sd.full(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_degenerate_grouping_s6_7():
    """Degenerate eigenvalues must be grouped into a single projector."""
    psi = _phase_ket()
    H = np.diag([1.0, 1.0]).astype(complex)
    op = Qobj(H, dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_observable_collapse_s6_8():
    """measure_observable must return an eigenvalue and a normalized collapsed state."""
    np.random.seed(42)
    psi = _phase_ket()
    op = sigmaz()
    val, state = measure_observable(psi, op)
    assert val in (1.0, -1.0)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose((op * state).full(), val * state.full(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_povm_collapse_s6_9():
    """measure_povm must return an index and a normalized collapsed state."""
    np.random.seed(42)
    psi = _phase_ket()
    U = _rand_unitary_s6(31, d=2)
    ops = [Qobj(np.outer(U[:, i], U[:, i].conj()), dims=[[2], [2]]) for i in range(2)]
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_dispatch_consistency_s6_10():
    """measurement_statistics / measure dispatch must match direct calls."""
    np.random.seed(42)
    psi = _phase_ket()
    op = sigmaz()
    v1, p1, pr1 = measurement_statistics(psi, op)
    v2, p2, pr2 = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-06, atol=1e-07)
    U = _rand_unitary_s6(37, d=2)
    ops = [Qobj(np.outer(U[:, i], U[:, i].conj()), dims=[[2], [2]]) for i in range(2)]
    s1, pr1 = measurement_statistics(psi, ops)
    s2, pr2 = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_sum_not_identity_raises_s6_11():
    """POVM operators not summing to identity must raise ValueError."""
    psi = _phase_ket()
    ops = [Qobj(np.diag([0.5, 0.5]).astype(complex), dims=[[2], [2]]), Qobj(np.diag([0.2, 0.2]).astype(complex), dims=[[2], [2]])]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_verify_input_type_errors_s6_12():
    """_verify_input must raise TypeError for non-Qobj inputs."""
    psi = _phase_ket()
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(2))
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.array([1, 0]), sigmaz())

def test_qsc_noobs_r2_verify_input_dim_mismatch_s6_13():
    """Dimension mismatch between op and state must raise ValueError."""
    psi = _phase_ket()
    op3 = Qobj(np.eye(3), dims=[[3], [3]])
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, op3)

def test_qsc_noobs_r2_povm_ket_operators_s6_14():
    """POVM given as kets (rank-1 projectors) must work."""
    psi = _phase_ket()
    kets = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, kets)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    p0_ref = np.abs(np.vdot(basis(2, 0).full().ravel(), psi.full().ravel())) ** 2
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_zero_probability_branch_s6_15():
    """Zero-probability outcomes must yield None collapsed state and 0 prob."""
    psi = basis(2, 0)
    ops = [Qobj(np.outer(basis(2, i).full().ravel(), basis(2, i).full().ravel().conj()), dims=[[2], [2]]) for i in range(2)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert states[1] is None
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _ket(v):
    v = np.asarray(v, dtype=complex)
    return Qobj(v.reshape(-1, 1), dims=[[v.size], [1]])

def _dm(v):
    v = np.asarray(v, dtype=complex)
    v = v / np.linalg.norm(v)
    return Qobj(np.outer(v, v.conj()), dims=[[v.size], [v.size]])

def _proj(v):
    v = np.asarray(v, dtype=complex)
    v = v / np.linalg.norm(v)
    return np.outer(v, v.conj())

def test_qsc_noobs_r2_close_povm_ket_complex_phase_identity_s7_1():
    rng = np.random.default_rng(42)
    d = 3
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    q = q * (np.diag(r) / np.abs(np.diag(r)))
    phases = np.exp(1j * np.array([0.3, 1.7, -2.4]))
    q = phases[:, None] * q
    ops = []
    for i in range(d):
        v = q[i].conj()
        ops.append(Qobj(np.outer(v, v.conj()), dims=[[d], [d]]))
    s = sum(ops)
    np.testing.assert_allclose(s.full(), np.eye(d), rtol=1e-10, atol=1e-10)
    psi = _ket([0.5, 0.5j, np.sqrt(0.5) * np.exp(1j * 0.7)])
    states, probs = measurement_statistics_povm(psi, ops)
    assert len(states) == d
    assert len(probs) == d
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-10)
    for i, p in enumerate(probs):
        if p > 1e-12:
            np.testing.assert_allclose(states[i].norm(), 1.0, rtol=1e-10, atol=1e-10)
            v = q[i].conj()
            expected_p = abs(np.vdot(v, psi.full().ravel())) ** 2
            np.testing.assert_allclose(p, expected_p, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(states[i].proj().full(), _proj(v), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_povm_dm_complex_phase_identity_s7_2():
    d = 2
    A0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[d], [d]])
    A1 = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex), dims=[[d], [d]])
    A1 = Qobj(np.exp(1j * 0.9) * A1.full(), dims=[[d], [d]])
    ops = [A0, A1]
    E = [op.dag() * op for op in ops]
    np.testing.assert_allclose(sum(E).full(), np.eye(d), rtol=1e-10, atol=1e-10)
    psi = np.array([0.6, 0.8j])
    rho = Qobj(np.outer(psi, psi.conj()), dims=[[d], [d]])
    states, probs = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[0], 0.36, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[1], 0.64, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(states[0].full(), np.diag([1.0, 0.0]), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(states[1].full(), np.diag([0.0, 1.0]), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_povm_ket_operators_input_s7_3():
    d = 2
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    k1p = Qobj(np.exp(1j * 1.3) * k1.full(), dims=[[d], [1]])
    ops = [k0, k1p]
    psi = _ket([1.0 / np.sqrt(2), 1j / np.sqrt(2)])
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[0], 0.5, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[1], 0.5, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(states[0].proj().full(), _proj([1, 0]), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(states[1].proj().full(), _proj([0, 1]), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_observable_complex_nonhermitian_operator_s7_4():
    d = 2
    lam0 = 1.0 + 2j
    lam1 = -0.5 + 0.3j
    op = Qobj(np.diag([lam0, lam1]), dims=[[d], [d]])
    psi = _ket([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 2
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-10)
    vals_sorted = sorted(values, key=lambda x: (np.real(x), np.imag(x)))
    expected_sorted = sorted([lam0, lam1], key=lambda x: (np.real(x), np.imag(x)))
    np.testing.assert_allclose(vals_sorted, expected_sorted, rtol=1e-10, atol=1e-10)
    P = sum(projectors)
    np.testing.assert_allclose(P.full(), np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_observable_degenerate_complex_s7_5():
    d = 3
    lam = 2.0 + 1j
    op = Qobj(lam * np.eye(d), dims=[[d], [d]])
    psi = _ket([1.0 / np.sqrt(3), 1.0 / np.sqrt(3), 1.0 / np.sqrt(3)])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], lam, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(projectors[0].full(), np.eye(d), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_dispatch_observable_vs_povm_s7_6():
    d = 2
    psi = _ket([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)])
    vals, projs, probs = measurement_statistics(psi, sigmaz())
    assert len(vals) == 2
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-10)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs2 = measurement_statistics(psi, ops)
    assert len(states) == 2
    np.testing.assert_allclose(sum(probs2), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sorted(probs), [0.5, 0.5], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sorted(probs2), [0.5, 0.5], rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_measure_dispatch_observable_s7_7():
    np.random.seed(42)
    d = 2
    psi = _ket([1.0, 0.0])
    val, state = measure(psi, sigmaz())
    np.testing.assert_allclose(val, 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(state.proj().full(), _proj([1, 0]), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_measure_dispatch_povm_s7_8():
    np.random.seed(42)
    d = 2
    psi = _ket([0.0, 1.0])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(psi, ops)
    assert idx == 1
    np.testing.assert_allclose(state.proj().full(), _proj([0, 1]), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_measure_povm_complex_phase_s7_9():
    np.random.seed(42)
    d = 2
    A0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[d], [d]])
    A1 = Qobj(np.exp(1j * 1.1) * np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex), dims=[[d], [d]])
    ops = [A0, A1]
    psi = _ket([0.0, 1.0])
    idx, state = measure_povm(psi, ops)
    assert idx == 1
    np.testing.assert_allclose(state.proj().full(), _proj([0, 1]), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_measure_observable_dm_complex_s7_10():
    np.random.seed(42)
    d = 2
    psi = np.array([0.6, 0.8j])
    rho = Qobj(np.outer(psi, psi.conj()), dims=[[d], [d]])
    val, state = measure_observable(rho, sigmaz())
    assert val in (1.0, -1.0)
    if val == 1.0:
        np.testing.assert_allclose(state.full(), np.diag([1.0, 0.0]), rtol=1e-10, atol=1e-10)
    else:
        np.testing.assert_allclose(state.full(), np.diag([0.0, 1.0]), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_measure_povm_dm_complex_s7_11():
    np.random.seed(42)
    d = 2
    psi = np.array([0.6, 0.8j])
    rho = Qobj(np.outer(psi, psi.conj()), dims=[[d], [d]])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx in (0, 1)
    if idx == 0:
        np.testing.assert_allclose(state.full(), np.diag([1.0, 0.0]), rtol=1e-10, atol=1e-10)
    else:
        np.testing.assert_allclose(state.full(), np.diag([0.0, 1.0]), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_povm_ket_zero_probability_none_s7_12():
    d = 2
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    psi = _ket([1.0, 0.0])
    states, probs = measurement_statistics_povm(psi, ops)
    assert states[0] is not None
    assert states[1] is None
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[1], 0.0, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_povm_dm_zero_probability_none_s7_13():
    d = 2
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    rho = _dm([1.0, 0.0])
    states, probs = measurement_statistics_povm(rho, ops)
    assert states[0] is not None
    assert states[1] is None
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[1], 0.0, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_observable_zero_probability_omitted_s7_14():
    d = 2
    psi = _ket([1.0, 0.0])
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(projectors[0].full(), _proj([1, 0]), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_observable_tol_threshold_s7_15():
    d = 2
    eps = 1e-12
    psi = _ket([np.sqrt(1 - eps), np.sqrt(eps)])
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz(), tol=1e-10)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[0], 1 - eps, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_povm_tol_threshold_s7_16():
    d = 2
    eps = 1e-12
    psi = _ket([np.sqrt(1 - eps), np.sqrt(eps)])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-10)
    assert states[1] is None
    np.testing.assert_allclose(probs[1], 0.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[0], 1 - eps, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_observable_tensor_dims_s7_17():
    psi = tensor(basis(2, 0), basis(2, 1))
    op = tensor(sigmaz(), sigmaz())
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], -1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_povm_not_sum_identity_raises_s7_18():
    d = 2
    ops = [basis(2, 0).proj()]
    psi = _ket([1.0, 0.0])
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_close_verify_input_type_errors_s7_19():
    with pytest.raises(TypeError):
        measurement_statistics_observable(_ket([1.0, 0.0]), np.eye(2))
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.array([1.0, 0.0]), sigmaz())

def test_qsc_noobs_r2_close_verify_input_dim_mismatch_s7_20():
    psi = basis(3, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, sigmaz())
    rho = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError):
        measurement_statistics_observable(rho, sigmaz())

def test_qsc_noobs_r2_close_povm_ket_phase_invariance_s7_21():
    d = 2
    psi = _ket([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)])
    ops1 = [basis(2, 0).proj(), basis(2, 1).proj()]
    ops2 = [Qobj(np.exp(1j * 0.5) * basis(2, 0).proj().full(), dims=[[d], [d]]), Qobj(np.exp(-1j * 0.5) * basis(2, 1).proj().full(), dims=[[d], [d]])]
    _, probs1 = measurement_statistics_povm(psi, ops1)
    _, probs2 = measurement_statistics_povm(psi, ops2)
    np.testing.assert_allclose(probs1, probs2, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_observable_phase_invariance_s7_22():
    d = 2
    psi1 = _ket([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)])
    psi2 = _ket(np.exp(1j * 0.8) * np.array([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)]))
    _, _, probs1 = measurement_statistics_observable(psi1, sigmaz())
    _, _, probs2 = measurement_statistics_observable(psi2, sigmaz())
    np.testing.assert_allclose(probs1, probs2, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_observable_complex_hermitian_s7_23():
    d = 2
    op = Qobj(np.array([[0.0, 1j], [-1j, 0.0]], dtype=complex), dims=[[d], [d]])
    assert op.isherm
    psi = _ket([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sum(projectors).full(), np.eye(d), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(expect(op, psi), 0.0, rtol=1e-10, atol=1e-10)
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, 0.0, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_observable_complex_hermitian_dm_s7_24():
    d = 2
    op = Qobj(np.array([[0.0, 1j], [-1j, 0.0]], dtype=complex), dims=[[d], [d]])
    psi = np.array([0.6, 0.8j])
    rho = Qobj(np.outer(psi, psi.conj()), dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-10)
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, expect(op, rho), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_close_measure_observable_ket_normalized_s7_25():
    np.random.seed(42)
    d = 2
    psi = _ket([0.6, 0.8])
    val, state = measure_observable(psi, sigmaz())
    assert state.isket
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-10, atol=1e-10)
    assert val in (1.0, -1.0)

def test_qsc_noobs_r2_close_measure_observable_dm_normalized_s7_26():
    np.random.seed(42)
    d = 2
    rho = _dm([0.6, 0.8])
    val, state = measure_observable(rho, sigmaz())
    assert state.isoper
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-10, atol=1e-10)
    assert val in (1.0, -1.0)

def test_qsc_noobs_r2_close_measure_povm_ket_normalized_s7_27():
    np.random.seed(42)
    d = 2
    psi = _ket([0.6, 0.8])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert state.isket
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-10, atol=1e-10)
    assert idx in (0, 1)

def test_qsc_noobs_r2_close_measure_povm_dm_normalized_s7_28():
    np.random.seed(42)
    d = 2
    rho = _dm([0.6, 0.8])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert state.isoper
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-10, atol=1e-10)
    assert idx in (0, 1)
