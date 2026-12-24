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
from qutip.measurement import _measurement_statistics_povm_dm, measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _complex_unitary_2d():
    """A deterministic unitary that is neither Hermitian nor symmetric."""
    c = 1.0 / np.sqrt(2.0)
    alpha = np.pi / 7.0
    beta = np.pi / 5.0
    return np.array([[c, c * np.exp(1j * alpha)], [c * np.exp(1j * beta), -c * np.exp(1j * (alpha + beta))]], dtype=complex)

def _complex_density_matrix_2d(seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _phase_state():
    return np.array([0.6, 0.8 * np.exp(1j * np.pi / 3.0)], dtype=complex)

def test_qsc_r1_public_povm_density_matrix_matches_complex_oracle_s4_1():
    state_data = _phase_state()
    rho_data = np.outer(state_data, state_data.conj())
    rho = qt.Qobj(rho_data, dims=[[2], [2]])
    e0 = np.array([1.0, 1j], dtype=complex) / np.sqrt(2.0)
    e1 = np.array([1.0, -1j], dtype=complex) / np.sqrt(2.0)
    effects = [qt.Qobj(e0.reshape(-1, 1), dims=[[2], [1]]), qt.Qobj(e1.reshape(-1, 1), dims=[[2], [1]])]
    collapsed_states, probabilities = measurement_statistics_povm(rho, effects)
    expected_probabilities = []
    expected_states = []
    for effect in (e0, e1):
        projector = np.outer(effect, effect.conj())
        unnormalized = projector @ rho_data @ projector
        probability = float(np.trace(unnormalized).real)
        expected_probabilities.append(probability)
        expected_states.append(unnormalized / probability)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    for actual, expected in zip(collapsed_states, expected_states):
        np.testing.assert_allclose(actual.full(), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(actual.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_density_matrix_povm_uses_nontrivial_op_dag_exactly_s4_2():
    """Exercise the private density-matrix oracle with a genuinely non-Hermitian op."""
    u_data = _complex_unitary_2d()
    rho_data = _complex_density_matrix_2d()
    assert not np.allclose(u_data, u_data.conj().T)
    assert not np.allclose(u_data, u_data.T)
    assert not np.allclose(u_data @ rho_data, u_data @ rho_data @ u_data.conj().T)
    unitary = qt.Qobj(u_data, dims=[[2], [2]])
    rho = qt.Qobj(rho_data, dims=[[2], [2]])
    collapsed_states, probabilities = _measurement_statistics_povm_dm(rho, [unitary])
    expected_unnormalized = u_data @ rho_data @ u_data.conj().T
    expected_probability = float(np.trace(expected_unnormalized).real)
    expected_collapsed = expected_unnormalized / expected_probability
    np.testing.assert_allclose(probabilities, [expected_probability], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed_states[0].full(), expected_collapsed, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed_states[0].tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_public_povm_completeness_uses_nontrivial_adjoint_s4_3():
    """The accepted operator-form POVM exposes op.dag() * op in completeness."""
    u_data = _complex_unitary_2d()
    unitary = qt.Qobj(u_data, dims=[[2], [2]])
    rho_data = _complex_density_matrix_2d()
    rho = qt.Qobj(rho_data, dims=[[2], [2]])
    expected_effect = unitary.dag() * unitary
    np.testing.assert_allclose(expected_effect.full(), np.eye(2), rtol=1e-06, atol=1e-07)
    assert not np.allclose(unitary.full(), unitary.dag().full())
    collapsed_states, probabilities = measurement_statistics_povm(rho, [unitary])
    expected_unnormalized = u_data @ rho_data @ u_data.conj().T
    expected_probability = float(np.trace(expected_unnormalized).real)
    expected_collapsed = expected_unnormalized / expected_probability
    np.testing.assert_allclose(probabilities, [expected_probability], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed_states[0].full(), expected_collapsed, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_statistics_match_eigenspace_oracle_s4_4():
    observable_data = np.array([[1.2, 0.4 + 0.3j], [0.4 - 0.3j, -0.7]], dtype=complex)
    observable = qt.Qobj(observable_data, dims=[[2], [2]])
    state_data = _phase_state()
    state = qt.Qobj(state_data, dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, observable)
    eigenvalues, eigenvectors = np.linalg.eigh(observable_data)
    rho_data = np.outer(state_data, state_data.conj())
    expected_values = []
    expected_projectors = []
    expected_probabilities = []
    for eigenvalue, eigenvector in zip(eigenvalues, eigenvectors.T):
        projector = np.outer(eigenvector, eigenvector.conj())
        probability = float(np.trace(projector @ rho_data).real)
        if probability >= 1e-12:
            expected_values.append(eigenvalue)
            expected_projectors.append(projector)
            expected_probabilities.append(probability)
    np.testing.assert_allclose(values, expected_values, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    for actual, expected in zip(projectors, expected_projectors):
        np.testing.assert_allclose(actual.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_statistics_group_degenerate_eigenspace_s4_5():
    observable = qt.Qobj(np.diag([1.0, 1.0, -1.0]), dims=[[3], [3]])
    state_data = np.array([0.4, 0.2j, np.sqrt(0.8)], dtype=complex)
    state_data /= np.linalg.norm(state_data)
    state = qt.Qobj(state_data, dims=[[3], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, observable)
    rho_data = np.outer(state_data, state_data.conj())
    p_positive = float(np.trace(rho_data[:2, :2]).real)
    p_negative = float(rho_data[2, 2].real)
    np.testing.assert_allclose(values, [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, [p_negative, p_positive], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.diag([0.0, 0.0, 1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[1].full(), np.diag([1.0, 1.0, 0.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_statistics_on_complex_two_qubit_space_s4_6():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    observable_data = a + a.conj().T
    psi_data = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi_data /= np.linalg.norm(psi_data)
    observable = qt.Qobj(observable_data, dims=[[2, 2], [2, 2]])
    state = qt.Qobj(psi_data.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    values, projectors, probabilities = measurement_statistics_observable(state, observable)
    rho_data = np.outer(psi_data, psi_data.conj())
    eigenvalues, eigenvectors = np.linalg.eigh(observable_data)
    expected_probabilities = [float(np.trace(np.outer(v, v.conj()) @ rho_data).real) for v in eigenvectors.T]
    np.testing.assert_allclose(values, eigenvalues, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    for actual, eigenvector in zip(projectors, eigenvectors.T):
        np.testing.assert_allclose(actual.full(), np.outer(eigenvector, eigenvector.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_on_density_matrix_preserves_normalization_s4_7():
    p0 = 0.7
    p1 = 1.0 - p0
    rho_data = np.diag([p0, p1]).astype(complex)
    rho = qt.Qobj(rho_data, dims=[[2], [2]])
    effects = [qt.Qobj(np.diag([1.0, 0.0]), dims=[[2], [2]]), qt.Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])]
    np.random.seed(42)
    index, collapsed = measure_povm(rho, effects)
    expected = np.diag([1.0, 0.0]) if index == 0 else np.diag([0.0, 1.0])
    np.testing.assert_allclose(collapsed.full(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(collapsed.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dispatch_statistics_match_direct_calls_s4_8():
    observable = qt.Qobj(np.array([[0.5, 0.3j], [-0.3j, -0.5]]), dims=[[2], [2]])
    state = qt.Qobj(_phase_state(), dims=[[2], [1]])
    direct = measurement_statistics_observable(state, observable)
    dispatched = measurement_statistics(state, observable)
    assert len(direct) == len(dispatched) == 3
    np.testing.assert_allclose(dispatched[0], direct[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dispatched[2], direct[2], rtol=1e-06, atol=1e-07)
    for actual, expected in zip(dispatched[1], direct[1]):
        np.testing.assert_allclose(actual.full(), expected.full(), rtol=1e-06, atol=1e-07)
    effects = [qt.Qobj(np.diag([1.0, 0.0]), dims=[[2], [2]]), qt.Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])]
    direct = measurement_statistics_povm(state, effects)
    dispatched = measurement_statistics(state, effects)
    np.testing.assert_allclose(dispatched[1], direct[1], rtol=1e-06, atol=1e-07)

def test_qsc_r1_dispatch_measure_matches_direct_calls_under_fixed_seed_s4_9():
    observable = qt.Qobj(np.diag([0.25, 1.5]), dims=[[2], [2]])
    state = qt.Qobj(_phase_state(), dims=[[2], [1]])
    np.random.seed(1234)
    direct_value, direct_state = measure_observable(state, observable)
    np.random.seed(1234)
    dispatched_value, dispatched_state = measure(state, observable)
    np.testing.assert_allclose(dispatched_value, direct_value, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dispatched_state.full(), direct_state.full(), rtol=1e-06, atol=1e-07)
    effects = [qt.Qobj(np.diag([1.0, 0.0]), dims=[[2], [2]]), qt.Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])]
    np.random.seed(1234)
    direct_index, direct_state = measure_povm(state, effects)
    np.random.seed(1234)
    dispatched_index, dispatched_state = measure(state, effects)
    assert dispatched_index == direct_index
    np.testing.assert_allclose(dispatched_state.full(), direct_state.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_tolerance_marks_impossible_outcome_as_none_s4_10():
    state = qt.Qobj(np.array([1.0, 0.0]), dims=[[2], [1]])
    effects = [qt.Qobj(np.diag([1.0, 0.0]), dims=[[2], [2]]), qt.Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])]
    collapsed_states, probabilities = measurement_statistics_povm(state, effects, tol=0.3)
    np.testing.assert_allclose(probabilities, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None

def test_qsc_r1_non_hermitian_density_matrix_rejected_by_observable_statistics_s4_11():
    state = qt.Qobj(np.array([[0.5, 0.2j], [0.0, 0.5]], dtype=complex), dims=[[2], [2]])
    observable = qt.Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]), dims=[[2], [2]])
    with pytest.raises(TypeError, match='non-hermitian density matrix'):
        measurement_statistics_observable(state, observable)

@pytest.mark.parametrize('bad_op,bad_state,error,match', [(np.eye(2), qt.Qobj([1.0, 0.0], dims=[[2], [1]]), TypeError, 'op must be a Qobj'), (qt.Qobj(np.eye(2), dims=[[2], [2]]), [1.0, 0.0], TypeError, 'state must be a Qobj'), (qt.Qobj(np.eye(2), dims=[[2], [2]]), qt.Qobj(np.array([[1.0, 0.0]]), dims=[[1], [2]]), ValueError, 'state must be a ket or a density matrix')])
def test_qsc_r1_invalid_input_contracts_s4_12(bad_op, bad_state, error, match):
    with pytest.raises(error, match=match):
        measurement_statistics_observable(bad_state, bad_op)

def test_qsc_r1_povm_dimension_mismatch_is_rejected_s4_13():
    state = qt.Qobj([1.0, 0.0], dims=[[2], [1]])
    effects = [qt.Qobj(np.eye(3), dims=[[3], [3]])]
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_povm(state, effects)

def test_qsc_r1_incomplete_povm_is_rejected_s4_14():
    state = qt.Qobj([1.0, 0.0], dims=[[2], [1]])
    effects = [qt.Qobj(np.diag([0.5, 0.5]), dims=[[2], [2]])]
    with pytest.raises(ValueError, match='must sum to identity'):
        measurement_statistics_povm(state, effects)

# === Segment 5 ===
import numpy as np
import pytest
import qutip as qt
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable

def _complex_mixed_density_matrix(d=2, seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    aa_dagger = a @ a.conj().T
    return aa_dagger / np.trace(aa_dagger)

def _qobj_matrix(op):
    return np.asarray(op.full(), dtype=complex)

def test_qsc_r2_measurement_statistics_povm_complex_density_matrix_matches_first_principles_s5_1():
    rho = _complex_mixed_density_matrix()
    rho_qobj = qt.Qobj(rho, dims=[[2], [2]])
    ops = [qt.basis(2, 0), qt.basis(2, 1)]
    collapsed_states, probabilities = measurement_statistics_povm(rho_qobj, ops)
    effects = [_qobj_matrix(op * op.dag()) for op in ops]
    expected_probabilities = [np.trace(effect @ rho) for effect in effects]
    np.testing.assert_allclose(probabilities, np.real(expected_probabilities), rtol=1e-06, atol=1e-07)
    for effect, probability, collapsed in zip(effects, expected_probabilities, collapsed_states):
        expected_collapsed = effect @ rho @ effect.conj().T / np.real(probability)
        np.testing.assert_allclose(_qobj_matrix(collapsed), expected_collapsed, rtol=1e-06, atol=1e-07)
    assert np.sum(probabilities) == pytest.approx(1.0, rel=1e-06, abs=1e-07)
    assert all((collapsed is not None for collapsed in collapsed_states))

def test_qsc_r2_measurement_statistics_povm_dm_takes_real_part_for_tolerated_imaginary_trace_s5_2():
    rho = np.array([[0.37 + 1e-10j, 0.0], [0.0, 0.63 - 1e-10j]], dtype=complex)
    rho_qobj = qt.Qobj(rho, dims=[[2], [2]])
    ops = [qt.basis(2, 0), qt.basis(2, 1)]
    collapsed_states, probabilities = measurement_statistics_povm(rho_qobj, ops, tol=1e-08)
    np.testing.assert_allclose(probabilities, [0.37, 0.63], rtol=1e-06, atol=1e-07)
    assert np.isrealobj(probabilities)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is not None
    np.testing.assert_allclose(_qobj_matrix(collapsed_states[0]), np.array([[0.37 + 1e-10j, 0.0], [0.0, 0.0]], dtype=complex) / 0.37, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_povm_dm_rejects_imaginary_trace_above_tolerance_s5_3():
    rho = np.array([[0.37 + 0.0001j, 0.0], [0.0, 0.63 - 0.0001j]], dtype=complex)
    rho_qobj = qt.Qobj(rho, dims=[[2], [2]])
    ops = [qt.basis(2, 0), qt.basis(2, 1)]
    with pytest.raises(TypeError, match='non-hermitian density matrix'):
        measurement_statistics_povm(rho_qobj, ops, tol=1e-08)

def test_qsc_r2_measurement_statistics_observable_complex_density_matrix_matches_projectors_s5_4():
    rho = _complex_mixed_density_matrix()
    state = qt.Qobj(rho, dims=[[2], [2]])
    observable = qt.Qobj(np.array([[0.5, 0.5j], [-0.5j, -0.5]], dtype=complex), dims=[[2], [2]])
    observable = observable + observable.dag()
    values, projectors, probabilities = measurement_statistics_observable(state, observable)
    eigenvalues, eigenvectors = observable.eigenstates()
    expected_values = []
    expected_probabilities = []
    expected_projectors = []
    for eigenvalue, eigenvector in zip(eigenvalues, eigenvectors):
        projector = _qobj_matrix(eigenvector.proj())
        probability = np.trace(projector @ rho)
        if probability >= 1e-12:
            expected_values.append(np.real(eigenvalue))
            expected_probabilities.append(np.real(probability))
            expected_projectors.append(projector)
    np.testing.assert_allclose(values, expected_values, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
    for actual, expected in zip(projectors, expected_projectors):
        np.testing.assert_allclose(_qobj_matrix(actual), expected, rtol=1e-06, atol=1e-07)
    assert np.sum(probabilities) == pytest.approx(1.0, rel=1e-06, abs=1e-07)

# === Segment 6 ===
import numpy as np
import qutip as qt
from qutip.measurement import measurement_statistics_povm

def _qobj_matrix_s6(op):
    return np.asarray(op.full(), dtype=complex)

def test_qsc_r2_measurement_statistics_povm_ket_matches_density_matrix_probabilities_s6_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    ket = qt.Qobj(psi[:, None], dims=[[2], [1]])
    density = qt.Qobj(rho, dims=[[2], [2]])
    ops = [qt.basis(2, 0), qt.basis(2, 1)]
    ket_states, ket_probabilities = measurement_statistics_povm(ket, ops)
    dm_states, dm_probabilities = measurement_statistics_povm(density, ops)
    ket_probabilities = np.asarray(ket_probabilities).reshape(-1)
    dm_probabilities = np.asarray(dm_probabilities).reshape(-1)
    np.testing.assert_allclose(ket_probabilities, dm_probabilities, rtol=1e-06, atol=1e-07)
    pauli_y = qt.sigmay().full()
    for op, probability, ket_state in zip(ops, ket_probabilities, ket_states):
        effect = op * op.dag()
        expected_state = effect.full() @ psi / np.sqrt(probability)
        actual_state = _qobj_matrix_s6(ket_state)
        np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.vdot(actual_state, pauli_y @ actual_state), np.vdot(expected_state, pauli_y @ expected_state), rtol=1e-06, atol=1e-07)
