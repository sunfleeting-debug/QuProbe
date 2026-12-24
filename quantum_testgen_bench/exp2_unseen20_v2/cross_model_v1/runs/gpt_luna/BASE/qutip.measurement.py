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
