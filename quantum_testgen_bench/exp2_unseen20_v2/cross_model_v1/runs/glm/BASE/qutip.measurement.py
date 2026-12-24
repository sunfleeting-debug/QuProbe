# === Segment 0 ===
import numpy as np
import pytest
import qutip as qt
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_measurement_statistics_povm_ket_with_operator_projectors_s0_1():
    state = (qt.basis(2, 0) + qt.basis(2, 1)) / np.sqrt(2)
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(probabilities, [0.5, 0.5], atol=1e-12)
    assert np.sum(probabilities) == pytest.approx(1.0)
    assert all((collapsed is not None for collapsed in collapsed_states))
    np.testing.assert_allclose(collapsed_states[0].full(), qt.basis(2, 0).full(), atol=1e-12)
    np.testing.assert_allclose(collapsed_states[1].full(), qt.basis(2, 1).full(), atol=1e-12)
    assert collapsed_states[0].norm() == pytest.approx(1.0)
    assert collapsed_states[1].norm() == pytest.approx(1.0)

def test_measurement_statistics_povm_density_matrix_with_operator_projectors_s0_2():
    state = qt.ket2dm((qt.basis(2, 0) + qt.basis(2, 1)) / np.sqrt(2))
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(probabilities, [0.5, 0.5], atol=1e-12)
    assert np.sum(probabilities) == pytest.approx(1.0)
    for collapsed, expected in zip(collapsed_states, [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]):
        np.testing.assert_allclose(collapsed.full(), expected.full(), atol=1e-12)
        assert collapsed.tr() == pytest.approx(1.0)
        np.testing.assert_allclose(collapsed.full(), collapsed.dag().full(), atol=1e-12)

def test_measurement_statistics_povm_accepts_all_ket_branch_s0_3():
    state = (qt.basis(2, 0) + qt.basis(2, 1)) / np.sqrt(2)
    ops = [qt.basis(2, 0), qt.basis(2, 1)]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(probabilities, [0.5, 0.5], atol=1e-12)
    np.testing.assert_allclose(collapsed_states[0].full(), qt.basis(2, 0).full(), atol=1e-12)
    np.testing.assert_allclose(collapsed_states[1].full(), qt.basis(2, 1).full(), atol=1e-12)

def test_measurement_statistics_povm_tolerance_discards_zero_probability_ket_s0_4():
    state = qt.basis(2, 0)
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops, tol=0.6)
    np.testing.assert_allclose(probabilities, [1.0, 0.0], atol=1e-12)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None
    np.testing.assert_allclose(collapsed_states[0].full(), state.full(), atol=1e-12)

def test_measurement_statistics_povm_tolerance_discards_zero_probability_density_matrix_s0_5():
    state = qt.ket2dm(qt.basis(2, 0))
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops, tol=0.6)
    np.testing.assert_allclose(probabilities, [1.0, 0.0], atol=1e-12)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None
    assert collapsed_states[0].tr() == pytest.approx(1.0)

def test_measurement_statistics_povm_rejects_incomplete_povm_s0_6():
    state = qt.basis(2, 0)
    ops = [qt.ket2dm(qt.basis(2, 0))]
    with pytest.raises(ValueError, match='must sum to identity'):
        measurement_statistics_povm(state, ops)

def test_measurement_statistics_povm_rejects_invalid_operator_type_s0_7():
    state = qt.basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_povm(state, [qt.qeye(2), object()])

def test_measurement_statistics_povm_rejects_invalid_state_type_s0_8():
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_povm(object(), ops)

def test_measurement_statistics_povm_rejects_bra_state_s0_9():
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_povm(qt.basis(2, 0).dag(), ops)

def test_measurement_statistics_povm_rejects_incompatible_ket_dimensions_s0_10():
    state = qt.basis(3, 0)
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_povm(state, ops)

def test_measurement_statistics_povm_rejects_incompatible_density_matrix_dimensions_s0_11():
    state = qt.ket2dm(qt.basis(3, 0))
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    with pytest.raises(ValueError, match='dims should match'):
        measurement_statistics_povm(state, ops)

def test_measurement_statistics_povm_rejects_nonhermitian_density_result_s0_12():
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    state = qt.Qobj([[1j, 0], [0, 0]])
    with pytest.raises(TypeError, match='non-hermitian density matrix'):
        measurement_statistics_povm(state, ops)

def test_measurement_statistics_observable_tolerance_omits_small_probability_s0_13():
    op = qt.Qobj([[0, 0], [0, 1]])
    state = qt.basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=0.6)
    np.testing.assert_allclose(values, [0.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, [1.0], atol=1e-12)
    assert len(projectors) == 1
    np.testing.assert_allclose(projectors[0].full(), qt.ket2dm(state).full(), atol=1e-12)

def test_measurement_statistics_observable_rejects_nonhermitian_density_result_s0_14():
    op = qt.Qobj([[0, 0], [0, 1]])
    state = qt.Qobj([[1j, 0], [0, 0]])
    with pytest.raises(TypeError, match='non-hermitian density matrix'):
        measurement_statistics_observable(state, op)

def test_measurement_statistics_observable_rejects_invalid_inputs_s0_15():
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(qt.basis(2, 0), object())
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(object(), qt.sigmaz())
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_observable(qt.basis(3, 0), qt.sigmaz())

def test_measure_povm_selects_and_collapses_requested_ket_s0_16(monkeypatch):
    state = (qt.basis(2, 0) + qt.basis(2, 1)) / np.sqrt(2)
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    captured = {}

    def choose_choice(size, p):
        captured['size'] = size
        captured['p'] = np.array(p)
        return 1
    monkeypatch.setattr(np.random, 'choice', choose_choice)
    index, collapsed = measure_povm(state, ops)
    assert index == 1
    assert captured['size'] == 2
    np.testing.assert_allclose(captured['p'], [0.5, 0.5], atol=1e-12)
    np.testing.assert_allclose(collapsed.full(), qt.basis(2, 1).full(), atol=1e-12)
    assert collapsed.norm() == pytest.approx(1.0)

def test_measure_povm_selects_and_collapses_requested_density_matrix_s0_17(monkeypatch):
    state = qt.ket2dm((qt.basis(2, 0) + qt.basis(2, 1)) / np.sqrt(2))
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    monkeypatch.setattr(np.random, 'choice', lambda size, p: 0)
    index, collapsed = measure_povm(state, ops)
    assert index == 0
    np.testing.assert_allclose(collapsed.full(), qt.ket2dm(qt.basis(2, 0)).full(), atol=1e-12)
    assert collapsed.tr() == pytest.approx(1.0)
    assert collapsed.isherm

def test_measurement_statistics_dispatches_observable_and_povm_s0_18():
    state = qt.basis(2, 0)
    observable_result = measurement_statistics(state, qt.sigmaz())
    assert len(observable_result) == 3
    values, projectors, probabilities = observable_result
    np.testing.assert_allclose(values, [1.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, [1.0], atol=1e-12)
    np.testing.assert_allclose(projectors[0].full(), qt.ket2dm(state).full(), atol=1e-12)
    povm_result = measurement_statistics(state, [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))])
    assert len(povm_result) == 2
    collapsed_states, probabilities = povm_result
    np.testing.assert_allclose(probabilities, [1.0, 0.0], atol=1e-12)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None

def test_measure_dispatches_observable_and_povm_s0_19(monkeypatch):
    state = qt.basis(2, 0)
    value, collapsed = measure(state, qt.qeye(2))
    assert value == pytest.approx(1.0)
    np.testing.assert_allclose(collapsed.full(), state.full(), atol=1e-12)
    monkeypatch.setattr(np.random, 'choice', lambda size, p: 1)
    ops = [qt.ket2dm(qt.basis(2, 0)), qt.ket2dm(qt.basis(2, 1))]
    index, collapsed = measure(state, ops)
    assert index == 1
    assert collapsed is None

# === Segment 1 ===
import numpy as np
import pytest
import qutip as qt
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_measurement_statistics_observable_for_mixed_state_s1_1():
    op = qt.sigmaz()
    state = qt.qeye(2) / 2
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(values, [-1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, [0.5, 0.5], atol=1e-12)
    assert np.sum(probabilities) == pytest.approx(1.0)
    np.testing.assert_allclose(sum(projectors).full(), qt.qeye(2).full(), atol=1e-12)
    for value, projector, probability in zip(values, projectors, probabilities):
        assert projector.isherm
        assert projector.tr() == pytest.approx(1.0)
        assert qt.expect(projector, state) == pytest.approx(probability)
        spectral_value = (projector * op * projector).tr() / projector.tr()
        assert spectral_value == pytest.approx(value)

def test_measurement_statistics_observable_for_pure_ket_s1_2():
    op = qt.sigmax()
    state = (qt.basis(2, 0) + qt.basis(2, 1)) / np.sqrt(2)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(values, [1.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, [1.0], atol=1e-12)
    assert len(projectors) == 1
    np.testing.assert_allclose(projectors[0].full(), ((qt.qeye(2) + op) / 2).full(), atol=1e-12)
    for projector, probability in zip(projectors, probabilities):
        assert abs(qt.expect(projector, state)) == pytest.approx(probability)

def test_measure_observable_selects_and_collapses_requested_eigenstate_s1_3(monkeypatch):
    state = (qt.basis(2, 0) + qt.basis(2, 1)) / np.sqrt(2)
    op = qt.sigmax()
    captured = {}

    def choose_choice(size, p):
        captured['size'] = size
        captured['p'] = np.array(p)
        return 0
    monkeypatch.setattr(np.random, 'choice', choose_choice)
    value, collapsed = measure_observable(state, op)
    assert captured['size'] == 1
    np.testing.assert_allclose(captured['p'], [1.0], atol=1e-12)
    assert value == pytest.approx(1.0)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    expected = projectors[0] * state / np.sqrt(probabilities[0])
    np.testing.assert_allclose(collapsed.full(), expected.full(), atol=1e-12)
    assert collapsed.norm() == pytest.approx(1.0)
    assert abs(qt.expect(op, collapsed) - value) == pytest.approx(1e-12)

# === Segment 2 ===
import numpy as np
import pytest
import qutip as qt
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_measurement_statistics_observable_on_composite_two_qubit_space_s2_1():
    op = qt.tensor(qt.sigmaz(), qt.sigmaz())
    state = (qt.tensor(qt.basis(2, 0), qt.basis(2, 0)) + qt.tensor(qt.basis(2, 1), qt.basis(2, 1))) / np.sqrt(2)
    composite_identity = qt.tensor(qt.qeye(2), qt.qeye(2))
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(values, [1.0], atol=1e-12)
    np.testing.assert_allclose(probabilities, [1.0], atol=1e-12)
    assert len(projectors) == 1
    np.testing.assert_allclose(projectors[0].full(), ((composite_identity + op) / 2).full(), atol=1e-12)
    for projector, probability in zip(projectors, probabilities):
        assert projector.dims == [[2, 2], [2, 2]]
        assert qt.expect(projector, state) == pytest.approx(probability)

# === Segment 3 ===
import numpy as np
import pytest
import qutip as qt
import qutip.measurement as measurement_module
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_measurement_statistics_observable_converts_small_complex_probability_s3_1(monkeypatch):
    """A negligible imaginary part is discarded from the expectation value."""
    state = qt.basis(2, 0)
    op = qt.sigmaz()
    monkeypatch.setattr(measurement_module, 'expect', lambda projector, state: 0.5 + 0.1j)
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=0.2)
    assert sorted(values) == [-1.0, 1.0]
    assert len(projectors) == 2
    assert np.allclose(probabilities, [0.5, 0.5])
    assert all((np.isreal(probability) for probability in probabilities))
    assert sum(probabilities) == pytest.approx(1.0)

def test_measurement_statistics_observable_rejects_large_imaginary_probability_s3_2(monkeypatch):
    """A non-negligible imaginary component indicates an invalid density matrix."""
    state = qt.basis(2, 0)
    op = qt.sigmaz()
    monkeypatch.setattr(measurement_module, 'expect', lambda projector, state: 0.5 + 0.1j)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, op, tol=0.05)

def test_measure_observable_density_matrix_collapse_s3_3():
    """Measuring a density matrix returns a collapsed density matrix."""
    state = qt.ket2dm(qt.basis(2, 0))
    value, collapsed = measure_observable(state, qt.sigmaz())
    assert value == pytest.approx(1.0)
    assert collapsed.isoper
    assert collapsed.dims == [[2], [2]]
    assert np.allclose(collapsed.full(), state.full())
    assert collapsed.tr() == pytest.approx(1.0)

def test_verify_input_rejects_non_operator_observable_s3_4():
    """The observable must be an operator, not a ket."""
    state = qt.basis(2, 0)
    invalid_op = qt.basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(state, invalid_op)

def test_measurement_statistics_observable_probability_conservation_s3_5():
    """The returned probabilities are normalized for a pure state."""
    state = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
    values, projectors, probabilities = measurement_statistics_observable(state, qt.sigmaz())
    assert sorted(values) == [-1.0, 1.0]
    assert np.allclose(probabilities, [0.5, 0.5])
    assert sum(probabilities) == pytest.approx(1.0)
    assert all((projector.isoper for projector in projectors))
    assert all((projector.dims == [[2], [2]] for projector in projectors))
