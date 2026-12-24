# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmaz
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _assert_qobj_close(actual, expected, atol=1e-10):
    assert isinstance(actual, Qobj)
    assert actual.dims == expected.dims
    assert np.allclose(actual.full(), expected.full(), atol=atol)

def test_measurement_statistics_povm_zero_probability_and_custom_tolerance_s0_1():
    zero = basis(2, 0)
    one = basis(2, 1)
    collapsed, probabilities = measurement_statistics_povm(zero, [zero, one], tol=1e-08)
    assert probabilities == [1.0, 0.0]
    assert collapsed[0] is not None
    assert collapsed[1] is None
    _assert_qobj_close(collapsed[0], zero)
    nearly_zero = (np.sqrt(1.0 - 1e-14) * zero + 1e-07 * one).unit()
    collapsed, probabilities = measurement_statistics_povm(nearly_zero, [zero, one], tol=1e-10)
    assert probabilities[0] > 1.0 - 1e-10
    assert probabilities[1] == 0.0
    assert collapsed[1] is None

def test_measurement_statistics_povm_density_matrix_branch_s0_2():
    zero = basis(2, 0)
    one = basis(2, 1)
    density_matrix = 0.3 * zero.proj() + 0.7 * one.proj()
    collapsed, probabilities = measurement_statistics_povm(density_matrix, [zero.proj(), one.proj()])
    assert np.allclose(probabilities, [0.3, 0.7], atol=1e-12)
    assert np.isclose(sum(probabilities), 1.0, atol=1e-12)
    for state, expected in zip(collapsed, [zero.proj(), one.proj()]):
        assert state is not None
        assert np.isclose(state.tr(), 1.0, atol=1e-12)
        assert np.isclose((state * state).tr(), 1.0, atol=1e-12)
        _assert_qobj_close(state, expected)

def test_measurement_statistics_povm_rejects_nonhermitian_density_matrix_s0_3():
    zero = basis(2, 0)
    one = basis(2, 1)
    plus_with_phase = (zero + 1j * one).unit()
    nonhermitian = Qobj([[1.0, 1.0], [0.0, 0.0]], dims=[[2], [2]])
    with pytest.raises(TypeError, match='non-hermitian'):
        measurement_statistics_povm(nonhermitian, [plus_with_phase.proj(), (zero - 1j * one).unit().proj()])

def test_measurement_statistics_observable_filters_zero_probability_outcomes_s0_4():
    zero = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(zero, sigmaz())
    assert len(values) == len(projectors) == len(probabilities) == 1
    assert np.isclose(values[0], 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 1.0, atol=1e-12)
    _assert_qobj_close(projectors[0], zero.proj())

def test_measurement_statistics_observable_groups_degenerate_eigenvalues_s0_5():
    zero = basis(3, 0)
    one = basis(3, 1)
    two = basis(3, 2)
    operator = Qobj(np.diag([0.0, 1e-12, 2.0]), dims=[[3], [3]])
    state = (zero + one + two).unit()
    values, projectors, probabilities = measurement_statistics_observable(state, operator, tol=1e-10)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert np.allclose(values, [5e-13, 2.0], atol=1e-10)
    assert np.allclose(probabilities, [2.0 / 3.0, 1.0 / 3.0], atol=1e-12)
    first_projector = projectors[0]
    second_projector = projectors[1]
    _assert_qobj_close(first_projector, zero.proj() + one.proj(), atol=1e-09)
    _assert_qobj_close(second_projector, two.proj(), atol=1e-09)
    _assert_qobj_close(first_projector * second_projector, Qobj(np.zeros((3, 3))))
    _assert_qobj_close(first_projector + second_projector, qeye(3))

def test_measurement_statistics_observable_density_matrix_and_identity_degeneracy_s0_6():
    zero = basis(2, 0)
    one = basis(2, 1)
    density_matrix = 0.25 * zero.proj() + 0.75 * one.proj()
    values, projectors, probabilities = measurement_statistics_observable(density_matrix, qeye(2))
    assert len(values) == len(projectors) == len(probabilities) == 1
    assert np.isclose(values[0], 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 1.0, atol=1e-12)
    _assert_qobj_close(projectors[0], qeye(2))

def test_measure_observable_is_deterministic_with_seed_and_collapses_state_s0_7():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + 2.0 * one).unit()
    np.random.seed(42)
    value, collapsed = measure_observable(state, sigmaz())
    assert value in (-1.0, 1.0)
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    if np.isclose(value, 1.0):
        _assert_qobj_close(collapsed, zero)
    else:
        _assert_qobj_close(collapsed, one)

def test_measure_observable_density_matrix_collapse_s0_8():
    zero = basis(2, 0)
    one = basis(2, 1)
    density_matrix = 0.4 * zero.proj() + 0.6 * one.proj()
    np.random.seed(42)
    value, collapsed = measure_observable(density_matrix, sigmaz())
    assert value in (-1.0, 1.0)
    assert np.isclose(collapsed.tr(), 1.0, atol=1e-12)
    assert np.isclose((collapsed * collapsed).tr(), 1.0, atol=1e-12)
    if np.isclose(value, 1.0):
        _assert_qobj_close(collapsed, zero.proj())
    else:
        _assert_qobj_close(collapsed, one.proj())

def test_measure_povm_returns_valid_index_and_normalized_collapsed_ket_s0_9():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + 2.0 * one).unit()
    np.random.seed(42)
    index, collapsed = measure_povm(state, [zero, one])
    assert index in (0, 1)
    assert collapsed is not None
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    if index == 0:
        _assert_qobj_close(collapsed, zero)
    else:
        _assert_qobj_close(collapsed, one)

def test_measure_povm_density_matrix_and_dispatch_statistics_s0_10():
    zero = basis(2, 0)
    one = basis(2, 1)
    density_matrix = 0.2 * zero.proj() + 0.8 * one.proj()
    povm = [zero.proj(), one.proj()]
    direct = measurement_statistics_povm(density_matrix, povm)
    dispatched = measurement_statistics(density_matrix, povm)
    assert np.allclose(direct[1], dispatched[1], atol=1e-12)
    assert np.allclose(direct[1], [0.2, 0.8], atol=1e-12)
    np.random.seed(42)
    index, collapsed = measure(density_matrix, povm)
    assert index in (0, 1)
    assert collapsed is not None
    assert np.isclose(collapsed.tr(), 1.0, atol=1e-12)
    _assert_qobj_close(collapsed, [zero.proj(), one.proj()][index])

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmaz
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measurement_statistics, measure

def _assert_qobj_close_s1(actual, expected, atol=1e-10):
    assert isinstance(actual, Qobj)
    assert actual.dims == expected.dims
    assert np.allclose(actual.full(), expected.full(), atol=atol)

def test_measurement_statistics_povm_ket_projectors_and_collapsed_states_s1_1():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + (1.0 + 2j) * one).unit()
    collapsed, probabilities = measurement_statistics_povm(state, [zero, one])
    assert len(collapsed) == 2
    assert np.allclose(probabilities, [1.0 / 6.0, 5.0 / 6.0], atol=1e-12)
    assert np.isclose(sum(probabilities), 1.0, atol=1e-12)
    for result, expected in zip(collapsed, (zero, one)):
        assert result.isket
        assert np.isclose(result.norm(), 1.0, atol=1e-12)
        _assert_qobj_close_s1(result.proj(), expected.proj())

def test_measurement_statistics_povm_completeness_and_input_validation_s1_2():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + one).unit()
    projectors = [zero.proj(), one.proj()]
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(state, [zero.proj()])
    with pytest.raises(ValueError, match='all operators or all kets'):
        measurement_statistics_povm(state, [zero, one.proj()])
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_povm(np.array([1.0, 0.0]), projectors)
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, [basis(3, i).proj() for i in range(3)])

def test_measurement_statistics_observable_non_degenerate_ket_s1_3():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + (1.0 + 1j) * one).unit()
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz())
    assert len(values) == len(projectors) == len(probabilities) == 2
    assert np.allclose(sorted(values), [-1.0, 1.0], atol=1e-12)
    assert np.isclose(sum(probabilities), 1.0, atol=1e-12)
    expected_projectors = {1.0: zero.proj(), -1.0: one.proj()}
    for value, projector, probability in zip(values, projectors, probabilities):
        expected = expected_projectors[float(np.real(value))]
        _assert_qobj_close_s1(projector, expected)
        _assert_qobj_close_s1(projector * projector, projector)
        _assert_qobj_close_s1(projector.dag(), projector)
        assert np.isclose(probability, (state.dag() * expected * state).real, atol=1e-12)
    _assert_qobj_close_s1(sum(projectors), qeye(2))

def test_measurement_dispatch_for_observable_matches_direct_statistics_s1_4():
    zero = basis(2, 0)
    one = basis(2, 1)
    state = (zero + 1j * one).unit()
    direct = measurement_statistics_observable(state, sigmaz())
    dispatched = measurement_statistics(state, sigmaz())
    assert len(direct) == len(dispatched) == 3
    assert np.allclose(direct[0], dispatched[0], atol=1e-12)
    assert np.allclose(direct[2], dispatched[2], atol=1e-12)
    for direct_projector, dispatched_projector in zip(direct[1], dispatched[1]):
        _assert_qobj_close_s1(direct_projector, dispatched_projector)
    np.random.seed(42)
    value, collapsed = measure(state, sigmaz())
    assert value in (-1.0, 1.0)
    assert collapsed.isket
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    expected = zero if np.isclose(value, 1.0) else one
    _assert_qobj_close_s1(collapsed.proj(), expected.proj())

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmaz, tensor
from qutip.measurement import measurement_statistics_observable, measurement_statistics_povm

def _assert_qobj_close_s2(actual, expected, atol=1e-10):
    assert isinstance(actual, Qobj)
    assert actual.dims == expected.dims
    assert np.allclose(actual.full(), expected.full(), atol=atol)

def test_observable_accepts_negligible_imaginary_probabilities_s2_1():
    state = Qobj(np.diag([0.7 + 1e-12j, 0.3 - 1e-12j]))
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz(), tol=1e-08)
    assert np.allclose(values, [-1, 1], atol=1e-12)
    assert np.allclose(probabilities, [0.3, 0.7], atol=1e-10)
    assert all((np.isreal(p) for p in probabilities))
    _assert_qobj_close_s2(projectors[0], basis(2, 1).proj())
    _assert_qobj_close_s2(projectors[1], basis(2, 0).proj())
    _assert_qobj_close_s2(projectors[0] + projectors[1], qeye(2))
    assert np.isclose(sum(probabilities), 1.0, atol=1e-10)

def test_observable_rejects_materially_complex_probability_s2_2():
    state = Qobj(np.diag([0.7 + 0.001j, 0.3 - 0.001j]))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, sigmaz(), tol=1e-08)

def test_povm_density_matrix_rejects_materially_complex_trace_s2_3():
    state = Qobj(np.diag([0.8 + 0.001j, 0.2 - 0.001j]))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(state, ops, tol=1e-08)

def test_measurement_input_rejects_non_operator_and_invalid_states_s2_4():
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(basis(2, 0), 1)
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(qeye(2) / 2, qeye(4))
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(basis(2, 0).dag(), sigmaz())

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmaz, tensor
from qutip.measurement import measurement_statistics_observable, measurement_statistics_povm

def _assert_qobj_close_s3(actual, expected, atol=1e-10):
    assert isinstance(actual, Qobj)
    assert actual.dims == expected.dims
    assert np.allclose(actual.full(), expected.full(), atol=atol)

def test_observable_accepts_negligible_imaginary_probabilities_s3_1():
    state = Qobj(np.diag([0.7 + 1e-12j, 0.3 - 1e-12j]))
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz(), tol=1e-08)
    assert np.allclose(values, [-1, 1], atol=1e-12)
    assert np.allclose(probabilities, [0.3, 0.7], atol=1e-10)
    assert all((np.isreal(p) for p in probabilities))
    _assert_qobj_close_s3(projectors[0], basis(2, 1).proj())
    _assert_qobj_close_s3(projectors[1], basis(2, 0).proj())
    _assert_qobj_close_s3(projectors[0] + projectors[1], qeye(2))
    assert np.isclose(sum(probabilities), 1.0, atol=1e-10)

def test_observable_rejects_materially_complex_probability_s3_2():
    state = Qobj(np.diag([0.7 + 0.001j, 0.3 - 0.001j]))
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, sigmaz(), tol=1e-08)

def test_povm_density_matrix_rounds_small_outcome_to_zero_s3_3():
    zero = basis(2, 0)
    one = basis(2, 1)
    ket_00 = tensor(zero, zero)
    ket_11 = tensor(one, one)
    psi = np.sqrt(0.8) * ket_00 + 1j * np.sqrt(0.2) * ket_11
    state = psi.proj() + 1e-12j * (ket_00.proj() - ket_11.proj())
    ops = [tensor(zero.proj(), qeye(2)), tensor(one.proj(), qeye(2))]
    _assert_qobj_close_s3(ops[0] + ops[1], tensor(qeye(2), qeye(2)))
    collapsed, probabilities = measurement_statistics_povm(state, ops, tol=0.25)
    assert probabilities == pytest.approx([0.8, 0.0], abs=1e-10)
    assert all((np.isreal(p) for p in probabilities))
    _assert_qobj_close_s3(collapsed[0], ket_00.proj())
    assert np.isclose(collapsed[0].tr(), 1.0, atol=1e-10)
    assert collapsed[1] is None

def test_povm_density_matrix_rejects_materially_complex_trace_s3_4():
    state = Qobj(np.diag([0.8 + 0.001j, 0.2 - 0.001j]))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(state, ops, tol=1e-08)

def test_measurement_input_rejects_non_operator_and_invalid_states_s3_5():
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(basis(2, 0), 1)
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(qeye(2) / 2, qeye(4))
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(basis(2, 0).dag(), sigmaz())

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmaz, tensor
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_qsc_noobs_r1_complex_kraus_statistics_for_ket_and_density_matrix_s4_1():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    k0 = np.diag(np.sqrt([0.2, 0.7])) @ u
    k1 = np.diag(np.sqrt([0.8, 0.3])) @ u
    operators = [Qobj(k0), Qobj(k1)]
    np.testing.assert_allclose(k0.conj().T @ k0 + k1.conj().T @ k1, np.eye(2), rtol=1e-06, atol=1e-07)
    assert not np.allclose(k0, k0.conj().T)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    ket = Qobj(psi)
    rho = np.outer(psi, psi.conj())
    y = np.array([[0, -1j], [1j, 0]])
    for state, is_ket in [(ket, True), (Qobj(rho), False)]:
        collapsed, probabilities = measurement_statistics_povm(state, operators)
        dispatched, dispatched_probabilities = measurement_statistics(state, operators)
        expected_probabilities = []
        for i, k in enumerate((k0, k1)):
            unnormalized = k @ rho @ k.conj().T
            probability = float(np.real(np.trace(unnormalized)))
            expected_probabilities.append(probability)
            expected_rho = unnormalized / probability
            np.testing.assert_allclose(dispatched_probabilities[i], probability, rtol=1e-06, atol=1e-07)
            if is_ket:
                expected_ket = k @ psi / np.sqrt(probability)
                np.testing.assert_allclose(collapsed[i].full().ravel(), expected_ket, rtol=1e-06, atol=1e-07)
                actual_rho = np.outer(collapsed[i].full().ravel(), collapsed[i].full().ravel().conj())
                dispatched_rho = dispatched[i].proj().full()
            else:
                actual_rho = collapsed[i].full()
                dispatched_rho = dispatched[i].full()
            np.testing.assert_allclose(actual_rho, expected_rho, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(dispatched_rho, expected_rho, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(y @ actual_rho), np.trace(y @ expected_rho), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-07)

def test_qsc_noobs_r1_ket_povm_conversion_and_zero_probability_outcomes_s4_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    state = Qobj(psi)
    outcome_kets = [basis(2, 0), basis(2, 1)]
    outcome_projectors = [ket.proj() for ket in outcome_kets]
    from_kets, ket_probs = measurement_statistics_povm(state, outcome_kets)
    from_ops, op_probs = measurement_statistics_povm(state, outcome_projectors)
    np.testing.assert_allclose(ket_probs, [0.36, 0.64], atol=1e-07)
    np.testing.assert_allclose(op_probs, ket_probs, atol=1e-07)
    for i in range(2):
        expected = outcome_projectors[i].full() @ psi / np.sqrt(ket_probs[i])
        np.testing.assert_allclose(from_kets[i].proj().full(), np.outer(expected, expected.conj()), atol=1e-07)
        np.testing.assert_allclose(from_ops[i].proj().full(), np.outer(expected, expected.conj()), atol=1e-07)
    for state in (basis(2, 0), basis(2, 0).proj()):
        collapsed, probabilities = measurement_statistics_povm(state, outcome_projectors)
        np.testing.assert_allclose(probabilities, [1.0, 0.0], atol=1e-07)
        assert collapsed[1] is None
        expected = state.proj().full() if state.isket else state.full()
        actual = collapsed[0].proj().full() if state.isket else collapsed[0].full()
        np.testing.assert_allclose(actual, expected, atol=1e-07)

def test_qsc_noobs_r1_observable_complex_basis_and_degenerate_subspace_s4_3():
    rng = np.random.default_rng(73)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    eigenvalues = np.array([-0.4, -0.4, 1.7])
    observable = Qobj(u @ np.diag(eigenvalues) @ u.conj().T)
    psi = np.array([0.5, 0.6 * np.exp(0.37j), np.sqrt(0.39) * np.exp(0.91j)])
    state = Qobj(psi)
    rho = np.outer(psi, psi.conj())
    reference_projectors = [u[:, :2] @ u[:, :2].conj().T, np.outer(u[:, 2], u[:, 2].conj())]
    assert not np.allclose(observable.full(), observable.full().real)
    for input_state in (state, Qobj(rho)):
        values, projectors, probabilities = measurement_statistics_observable(input_state, observable)
        dispatched = measurement_statistics(input_state, observable)
        np.testing.assert_allclose(values, [-0.4, 1.7], atol=1e-07)
        np.testing.assert_allclose(dispatched[0], values, atol=1e-07)
        for i, (projector, reference) in enumerate(zip(projectors, reference_projectors)):
            probability = float(np.real(np.trace(reference @ rho)))
            np.testing.assert_allclose(projector.full(), reference, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(dispatched[1][i].full(), reference, atol=1e-07)
            np.testing.assert_allclose(probabilities[i], probability, atol=1e-07)
            np.testing.assert_allclose(dispatched[2][i], probability, atol=1e-07)
            np.testing.assert_allclose(observable.full() @ reference, eigenvalues[[0, 2][i]] * reference, atol=1e-07)
        np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-07)

def test_qsc_noobs_r1_observable_tolerance_filters_weak_outcomes_s4_4():
    psi = np.array([np.sqrt(0.02), np.sqrt(0.98) * np.exp(0.73j)])
    observable = sigmaz()
    for state in (Qobj(psi), Qobj(np.outer(psi, psi.conj()))):
        values, projectors, probabilities = measurement_statistics_observable(state, observable, tol=0.03)
        np.testing.assert_allclose(values, [-1.0], atol=1e-07)
        np.testing.assert_allclose(probabilities, [0.98], atol=1e-07)
        np.testing.assert_allclose(projectors[0].full(), np.array([[0, 0], [0, 1]]), atol=1e-07)

def test_qsc_noobs_r1_rejects_invalid_inputs_and_nonhermitian_density_s4_5():
    state = basis(2, 0)
    projectors = [basis(2, i).proj() for i in range(2)]
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(state, np.eye(2))
    with pytest.raises(ValueError, match='op must be all operators'):
        measurement_statistics_observable(state, basis(2, 0))
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([1, 0]), sigmaz())
    with pytest.raises(ValueError, match='state must be a ket'):
        measurement_statistics_observable(state.dag(), sigmaz())
    composite_state = tensor(basis(2, 0), basis(2, 1))
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_observable(composite_state, Qobj(np.diag([0, 1, 2, 3])))
    with pytest.raises(ValueError, match='dims should match'):
        measurement_statistics_observable(composite_state.proj(), Qobj(np.diag([0, 1, 2, 3])))
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(state, [projectors[0]])
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_povm(state, [basis(3, i).proj() for i in range(3)])
    nonhermitian = Qobj(np.diag([0.5 + 0.1j, 0.5 - 0.1j]))
    with pytest.raises(TypeError, match='non-hermitian density matrix'):
        measurement_statistics_povm(nonhermitian, projectors)
    with pytest.raises(TypeError, match='non-hermitian density matrix'):
        measurement_statistics_observable(nonhermitian, sigmaz())

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmaz
from qutip.measurement import measure, measure_observable, measure_povm

@pytest.mark.parametrize('density_matrix', [False, True])
def test_qsc_noobs_r1_seedless_sampling_checks_probabilities_and_collapse_s5_1(monkeypatch, density_matrix):
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    state = Qobj(rho) if density_matrix else Qobj(psi)
    projectors = [basis(2, i).proj() for i in range(2)]
    observed_probabilities = []
    expected_probabilities = ([0.36, 0.64], [0.36, 0.64], [0.64, 0.36], [0.64, 0.36])

    def choose_second(n, p):
        assert n == 2
        call_index = len(observed_probabilities)
        assert call_index < len(expected_probabilities)
        np.testing.assert_allclose(p, expected_probabilities[call_index], atol=1e-07)
        observed_probabilities.append(np.asarray(p).copy())
        return 1
    monkeypatch.setattr(np.random, 'choice', choose_second)
    for function, specification in ((measure_povm, projectors), (measure, projectors), (measure_observable, sigmaz()), (measure, sigmaz())):
        result, collapsed = function(state, specification)
        assert result == 1
        expected_basis_index = 1 if isinstance(specification, list) else 0
        expected_projector = basis(2, expected_basis_index).proj().full()
        actual = collapsed.full() if density_matrix else collapsed.proj().full()
        np.testing.assert_allclose(actual, expected_projector, atol=1e-07)
    assert len(observed_probabilities) == 4

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmay, sigmaz
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_noobs_r2_povm_ket_and_density_matrix_match_projector_oracle_s6_1():
    psi_array = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = Qobj(psi_array)
    rho = Qobj(np.outer(psi_array, psi_array.conj()))
    projectors = [basis(2, 0).proj(), basis(2, 1).proj()]
    ket_states, ket_probs = measurement_statistics_povm(psi, projectors)
    dm_states, dm_probs = measurement_statistics_povm(rho, projectors)
    expected_probs = np.array([0.36, 0.64])
    np.testing.assert_allclose(ket_probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dm_probs, expected_probs, rtol=1e-06, atol=1e-07)
    for idx, expected in enumerate((basis(2, 0).proj(), basis(2, 1).proj())):
        assert ket_states[idx] is not None
        assert dm_states[idx] is not None
        np.testing.assert_allclose(ket_states[idx].proj().full(), expected.full(), atol=1e-07)
        np.testing.assert_allclose(dm_states[idx].full(), expected.full(), atol=1e-07)
        np.testing.assert_allclose(ket_states[idx].norm(), 1.0, atol=1e-07)
        np.testing.assert_allclose(dm_states[idx].tr(), 1.0, atol=1e-07)

def test_qsc_noobs_r2_povm_complex_kraus_action_matches_direct_formula_s6_2():
    psi_array = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho_array = np.outer(psi_array, psi_array.conj())
    rho = Qobj(rho_array)
    k0 = Qobj(np.diag([1.0, np.sqrt(0.25)]))
    k1 = Qobj(np.array([[0, np.sqrt(0.75)], [0, 0]], dtype=complex))
    states, probs = measurement_statistics_povm(rho, [k0, k1])
    expected_raw = [k0.full() @ rho_array @ k0.full().conj().T, k1.full() @ rho_array @ k1.full().conj().T]
    expected_probs = np.array([np.trace(x).real for x in expected_raw])
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-07)
    for state, raw, probability in zip(states, expected_raw, expected_probs):
        np.testing.assert_allclose(state.full(), raw / probability, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_zero_probability_povm_outcome_is_none_s6_3():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert states[0] is not None
    assert states[1] is None
    np.testing.assert_allclose(probs, [1.0, 0.0], atol=1e-07)

def test_qsc_noobs_r2_observable_degenerate_group_uses_subspace_projector_s6_4():
    psi = Qobj(np.array([1, 1j, 1, -1j], dtype=complex) / 2)
    op = Qobj(np.diag([0.0, 0.0, 2.0, 2.0]))
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 2
    np.testing.assert_allclose(values, [0.0, 2.0], atol=1e-07)
    np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.diag([1, 1, 0, 0]), atol=1e-07)
    np.testing.assert_allclose(projectors[1].full(), np.diag([0, 0, 1, 1]), atol=1e-07)

def test_qsc_noobs_r2_observable_statistics_match_pauli_y_analytical_values_s6_5():
    psi = Qobj(np.array([1.0, 1j], dtype=complex) / np.sqrt(2))
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    np.testing.assert_allclose(values, [1.0], atol=1e-07)
    np.testing.assert_allclose(probs, [1.0], atol=1e-07)
    assert len(projectors) == 1
    np.testing.assert_allclose(projectors[0].full(), (qeye(2) + sigmay()).full() / 2, atol=1e-07)

def test_qsc_noobs_r2_dispatch_statistics_agrees_with_specialized_paths_s6_6():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    obs = sigmaz()
    povm = [basis(2, 0).proj(), basis(2, 1).proj()]
    dispatched_obs = measurement_statistics(psi, obs)
    specialized_obs = measurement_statistics_observable(psi, obs)
    np.testing.assert_allclose(dispatched_obs[0], specialized_obs[0], atol=1e-07)
    np.testing.assert_allclose(dispatched_obs[2], specialized_obs[2], atol=1e-07)
    for a, b in zip(dispatched_obs[1], specialized_obs[1]):
        np.testing.assert_allclose(a.full(), b.full(), atol=1e-07)
    dispatched_povm = measurement_statistics(psi, povm)
    specialized_povm = measurement_statistics_povm(psi, povm)
    np.testing.assert_allclose(dispatched_povm[1], specialized_povm[1], atol=1e-07)
    for a, b in zip(dispatched_povm[0], specialized_povm[0]):
        np.testing.assert_allclose(a.full(), b.full(), atol=1e-07)

def test_qsc_noobs_r2_observable_rejects_nonoperator_and_dimension_mismatch_s6_7():
    psi = basis(2, 0)
    with pytest.raises(ValueError, match='all operators or all kets'):
        measurement_statistics_observable(psi, basis(2, 0))
    with pytest.raises(ValueError, match='compatible'):
        measurement_statistics_observable(psi, qeye(3))

def test_qsc_noobs_r2_dephasing_povm_preserves_trace_and_matches_direct_action_s6_8():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho_array = a @ a.conj().T
    rho_array /= np.trace(rho_array)
    rho = Qobj(rho_array)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    reconstructed = sum((p * state.full() for p, state in zip(probs, states) if state is not None), np.zeros((2, 2), dtype=complex))
    expected = sum((op.full() @ rho_array @ op.full() for op in ops), np.zeros((2, 2), dtype=complex))
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-07)

def test_qsc_noobs_r2_observable_measurement_dispatch_and_collapse_are_consistent_s6_9():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    np.random.seed(7)
    dispatched_value, dispatched_state = measure(psi, sigmaz())
    np.random.seed(7)
    direct_value, direct_state = measure_observable(psi, sigmaz())
    assert dispatched_value == direct_value
    np.testing.assert_allclose(dispatched_state.proj().full(), direct_state.proj().full(), atol=1e-07)
    np.testing.assert_allclose((sigmaz() * dispatched_state).full(), dispatched_value * dispatched_state.full(), atol=1e-07)
