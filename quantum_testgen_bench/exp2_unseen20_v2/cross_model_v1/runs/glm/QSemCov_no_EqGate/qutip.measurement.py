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

# === Segment 4 ===
import numpy as np
import pytest
import qutip as qt
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_qsc_r1_observable_statistics_use_complex_hermitian_spectrum_s4_1():
    op_data = np.array([[1.0, 1j], [-1j, 2.0]], dtype=complex)
    op = qt.Qobj(op_data)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = qt.Qobj(psi)
    rho = np.outer(psi, psi.conj())
    eigenvalues, projectors, probabilities = measurement_statistics_observable(state, op)
    ref_values, ref_vectors = np.linalg.eigh(op_data)
    ref_projectors = []
    ref_probabilities = []
    for value in ref_values:
        vector = ref_vectors[:, np.argmin(np.abs(ref_values - value))]
        projector = np.outer(vector, vector.conj())
        ref_projectors.append(projector)
        ref_probabilities.append(np.real(np.trace(projector @ rho)))
    np.testing.assert_allclose(eigenvalues, ref_values, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray([p.full() for p in projectors]), np.asarray(ref_projectors), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, ref_probabilities, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_statistics_density_matrix_and_complex_offdiagonal_s4_2():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_data = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = qt.Qobj(rho_data)
    op_data = np.array([[0.7, 0.2 + 0.4j, -0.1j], [0.2 - 0.4j, 1.3, 0.25], [0.1j, 0.25, 2.1]], dtype=complex)
    op = qt.Qobj(op_data)
    eigenvalues, projectors, probabilities = measurement_statistics_observable(rho, op)
    ref_values, ref_vectors = np.linalg.eigh(op_data)
    expected_projectors = []
    expected_probabilities = []
    for value in ref_values:
        vector = ref_vectors[:, np.argmin(np.abs(ref_values - value))]
        projector = np.outer(vector, vector.conj())
        expected_projectors.append(projector)
        expected_probabilities.append(np.real(np.trace(projector @ rho_data)))
    np.testing.assert_allclose(eigenvalues, ref_values, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray([p.full() for p in projectors]), np.asarray(expected_projectors), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_dispatch_matches_explicit_dispatch_s4_3(monkeypatch):
    op = qt.Qobj(np.diag([0.25, 1.75]))
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = qt.Qobj(psi)
    monkeypatch.setattr(np.random, 'choice', lambda *args, **kwargs: 1)
    dispatched_value, dispatched_state = measure(state, op)
    explicit_value, explicit_state = measure_observable(state, op)
    assert dispatched_value == explicit_value
    np.testing.assert_allclose(dispatched_state.full(), explicit_state.full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(dispatched_state.full().ravel(), dispatched_state.full().ravel().conj()), np.diag([0.0, 1.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_returns_the_selected_adjoint_dependent_branch_s4_4(monkeypatch):
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = qt.Qobj(psi)
    op0 = qt.Qobj(np.array([[0.0, 1j], [0.0, 0.0]], dtype=complex))
    op1 = qt.Qobj(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex))
    monkeypatch.setattr(np.random, 'choice', lambda *args, **kwargs: 0)
    index, collapsed = measure_povm(state, [op0, op1])
    assert index == 0
    expected = (op0 * state).full()
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(collapsed.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_statistics_support_complex_mixed_density_matrix_s4_5():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho_data = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = qt.Qobj(rho_data)
    effects = [qt.Qobj(np.diag([1.0, 0.0, 0.0])), qt.Qobj(np.diag([0.0, 1.0, 0.0])), qt.Qobj(np.diag([0.0, 0.0, 1.0]))]
    collapsed, probabilities = measurement_statistics_povm(rho, effects)
    expected_probabilities = np.real(np.diag(rho_data))
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    for index, effect in enumerate(effects):
        expected = (effect * rho * effect).full()
        expected /= expected_probabilities[index]
        np.testing.assert_allclose(collapsed[index].full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_povm_handles_zero_probability_effects_s4_6():
    psi = np.array([1.0, 0.0], dtype=complex)
    state = qt.Qobj(psi)
    effects = [qt.Qobj(np.diag([1.0, 0.0])), qt.Qobj(np.diag([0.0, 1.0]))]
    collapsed, probabilities = measurement_statistics_povm(state, effects)
    np.testing.assert_allclose(probabilities, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert collapsed[0] is not None
    assert collapsed[1] is None

def test_qsc_r1_measurement_statistics_povm_rejects_incomplete_povm_s4_7():
    state = qt.Qobj(np.array([1.0, 0.0], dtype=complex))
    incomplete = [qt.Qobj(np.diag([1.0, 0.0]))]
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(state, incomplete)

# === Segment 5 ===
import numpy as np
import pytest
import qutip as qt
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _assert_pure_state_invariants(actual, expected):
    """Compare pure states without depending on eigenvector gauge."""
    actual_data = np.asarray(actual.full()).reshape(-1)
    expected_data = np.asarray(expected.full()).reshape(-1)
    np.testing.assert_allclose(np.outer(actual_data, actual_data.conj()), np.outer(expected_data, expected_data.conj()), rtol=1e-06, atol=1e-07)
    for pauli in (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)):
        actual_expectation = np.vdot(actual_data, pauli @ actual_data)
        expected_expectation = np.vdot(expected_data, pauli @ expected_data)
        np.testing.assert_allclose(actual_expectation, expected_expectation, rtol=1e-06, atol=1e-07)

def _assert_same_measurement_result(left, right):
    """Compare dispatch results while respecting pure-state gauge freedom."""
    if isinstance(left, qt.Qobj):
        assert isinstance(right, qt.Qobj)
        if left.isket:
            _assert_pure_state_invariants(left, right)
        else:
            np.testing.assert_allclose(left.full(), right.full(), rtol=1e-06, atol=1e-07)
    elif isinstance(left, (list, tuple)):
        assert isinstance(right, (list, tuple))
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right):
            _assert_same_measurement_result(left_item, right_item)
    elif left is None:
        assert right is None
    else:
        np.testing.assert_allclose(left, right, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_ket_uses_nonidentity_adjoint_in_observable_statistics_s5_1():
    """
    The POVM operators are intentionally non-Hermitian and non-symmetric.

    They satisfy op_i.dag() * op_i = E_i, where E_0 and E_1 are complementary
    rank-one projectors. The adjoint is therefore essential to the completeness
    check, while the returned probabilities and collapsed states correspond to
    the original operators.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = qt.Qobj(psi)
    op0 = qt.Qobj(np.array([[0.0, 1j], [0.0, 0.0]], dtype=complex))
    op1 = qt.Qobj(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex))
    assert not op0.isherm
    assert not op1.isherm
    assert not np.allclose(op0.full(), op0.dag().full())
    assert not np.allclose(op1.full(), op1.dag().full())
    collapsed, probabilities = measurement_statistics_povm(state, [op0, op1])
    expected_probabilities = np.array([np.abs(psi[1]) ** 2, np.abs(psi[0]) ** 2])
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    _assert_pure_state_invariants(collapsed[0], qt.basis(2, 0))
    _assert_pure_state_invariants(collapsed[1], qt.basis(2, 1))
    effects = [op.dag() * op for op in (op0, op1)]
    np.testing.assert_allclose((effects[0] + effects[1]).full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_density_matrix_uses_nonidentity_adjoint_in_collapsed_state_s5_2():
    rng = np.random.default_rng(42)
    dimension = 2
    generator = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    rho_data = generator @ generator.conj().T
    rho_data /= np.trace(rho_data)
    rho = qt.Qobj(rho_data)
    op0 = qt.Qobj(np.array([[0.0, 1j], [0.0, 0.0]], dtype=complex))
    op1 = qt.Qobj(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex))
    assert not op0.isherm
    assert not op1.isherm
    collapsed, probabilities = measurement_statistics_povm(rho, [op0, op1])
    expected_probabilities = np.array([np.real(rho_data[1, 1]), np.real(rho_data[0, 0])])
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    expected0 = (op0 * rho * op0.dag()).full()
    expected1 = (op1 * rho * op1.dag()).full()
    expected0 /= expected_probabilities[0]
    expected1 /= expected_probabilities[1]
    np.testing.assert_allclose(collapsed[0].full(), expected0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed[1].full(), expected1, rtol=1e-06, atol=1e-07)
    assert not np.allclose(expected0, (op0 * rho * op0).full())
    assert not np.allclose(expected1, (op1 * rho * op1).full())

def test_qsc_r1_povm_density_matrix_adjoint_changes_observable_outcome_s5_3():
    """
    Exercise a density matrix for which replacing op.dag() by op changes both
    the unnormalized outcome and its probability. This directly detects an
    implementation that accidentally uses the non-adjointed operator.
    """
    rho_data = np.array([[0.25, 0.0], [0.0, 0.75]], dtype=complex)
    rho = qt.Qobj(rho_data)
    op0 = qt.Qobj(np.array([[0.0, 1j], [0.0, 0.0]], dtype=complex))
    op1 = qt.Qobj(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex))
    collapsed, probabilities = measurement_statistics_povm(rho, [op0, op1])
    np.testing.assert_allclose(probabilities, np.array([0.75, 0.25]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed[0].full(), np.array([[1.0, 0.0], [0.0, 0.0]]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed[1].full(), np.array([[0.0, 0.0], [0.0, 1.0]]), rtol=1e-06, atol=1e-07)
    without_adjoint0 = (op0 * rho * op0).full()
    without_adjoint1 = (op1 * rho * op1).full()
    assert not np.allclose(without_adjoint0, (op0 * rho * op0.dag()).full())
    assert not np.allclose(without_adjoint1, (op1 * rho * op1.dag()).full())

# === Segment 6 ===
import numpy as np
import pytest
import qutip as qt
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm, _measurement_statistics_povm_dm

def _complex_mixed_density_matrix(seed=42, dim=2):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    gram = a @ a.conj().T
    rho = gram / np.trace(gram)
    return qt.Qobj(rho, dims=[[dim], [dim]])

def test_qsc_r2_povm_density_matrix_small_imaginary_probability_is_real_s6_1():
    """Exercise the complex-probability branch whose imaginary part is negligible."""
    rho = _complex_mixed_density_matrix(seed=42, dim=2)
    tol = 1e-06
    perturbation = np.diag([2.5e-07 + 0j, 2.5e-07 + 0j])
    rho = qt.Qobj(np.asarray(rho.full()) + perturbation, dims=[[2], [2]])
    p0 = qt.Qobj(np.array([[1.0 + 0j, 0.0], [0.0, 0.0]]), dims=[[2], [2]])
    p1 = qt.Qobj(np.array([[0.0 + 0j, 0.0], [0.0, 1.0 + 0j]]), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [p0, p1], tol=tol)
    expected_states = []
    expected_probabilities = []
    rho_array = np.asarray(rho.full())
    for projector in (p0, p1):
        projector_array = np.asarray(projector.full())
        transformed = projector_array @ rho_array @ projector_array.conj().T
        raw_probability = np.trace(transformed)
        assert np.iscomplexobj(raw_probability)
        assert abs(np.imag(raw_probability)) <= tol
        probability = float(np.real(raw_probability))
        expected_probabilities.append(probability)
        expected_states.append(transformed / probability)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    for actual_state, expected_state in zip(collapsed_states, expected_states):
        np.testing.assert_allclose(np.asarray(actual_state.full()), expected_state, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_density_matrix_phase_effect_matches_private_reference_s6_2():
    """A complex POVM operator can produce a complex trace that is corrected in place."""
    rho = _complex_mixed_density_matrix(seed=42, dim=2)
    phase = np.exp(1j * 1e-10)
    op = qt.Qobj(phase * np.eye(2), dims=[[2], [2]])
    tol = 1e-08
    public_states, public_probabilities = measurement_statistics_povm(rho, [op], tol=tol)
    private_states, private_probabilities = _measurement_statistics_povm_dm(rho, [op], tol=tol)
    rho_array = np.asarray(rho.full())
    op_array = np.asarray(op.full())
    transformed = op_array @ rho_array @ op_array.conj().T
    raw_probability = np.trace(transformed)
    expected_probability = float(np.real(raw_probability))
    expected_state = transformed / expected_probability
    assert np.iscomplexobj(raw_probability)
    assert abs(np.imag(raw_probability)) <= tol
    np.testing.assert_allclose(public_probabilities, [expected_probability], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(private_probabilities, [expected_probability], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(public_states[0].full()), expected_state, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(private_states[0].full()), expected_state, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_density_matrix_large_imaginary_probability_raises_s6_3():
    """A complex probability above the tolerance follows the documented error contract."""
    rho = _complex_mixed_density_matrix(seed=42, dim=2)
    rho_array = np.asarray(rho.full()).copy()
    rho_array[0, 0] += 1.1e-06j
    rho_array[1, 1] -= 1.1e-06j
    rho = qt.Qobj(rho_array, dims=[[2], [2]])
    p0 = qt.Qobj(np.array([[1.0 + 0j, 0.0], [0.0, 0.0]]), dims=[[2], [2]])
    p1 = qt.Qobj(np.array([[0.0 + 0j, 0.0], [0.0, 1.0 + 0j]]), dims=[[2], [2]])
    with pytest.raises(TypeError, match='^Not defined for non-hermitian density matrix$'):
        measurement_statistics_povm(rho, [p0, p1], tol=1e-06)
