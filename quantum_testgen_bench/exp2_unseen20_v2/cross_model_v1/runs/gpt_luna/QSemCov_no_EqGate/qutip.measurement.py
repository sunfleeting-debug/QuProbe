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
from qutip import Qobj, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics], ids=['direct', 'dispatch'])
@pytest.mark.parametrize('state_kind', ['ket', 'mixed'])
@pytest.mark.parametrize('dim', [2, 4])
def test_qsc_r1_general_complex_kraus_statistics_and_basis_covariance_s4_1(statistics, state_kind, dim):
    rng = np.random.default_rng(4200 + dim)
    space_dims = [2] if dim == 2 else [2, 2]
    z = rng.normal(size=(3 * dim, dim)) + 1j * rng.normal(size=(3 * dim, dim))
    isometry, r = np.linalg.qr(z)
    isometry *= np.diag(r) / np.abs(np.diag(r))
    kraus = [isometry[i * dim:(i + 1) * dim, :].copy() for i in range(3)]
    np.testing.assert_allclose(sum((k.conj().T @ k for k in kraus)), np.eye(dim), rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(sum((k @ k.conj().T for k in kraus)) - np.eye(dim)) > 1e-06
    for k in kraus:
        assert np.linalg.norm(k - k.conj().T) > 1e-06
        assert np.linalg.norm(k - k.T) > 1e-06
        assert np.linalg.norm(k - k.conj()) > 1e-06
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    if state_kind == 'ket':
        rho = np.outer(psi, psi.conj())
    else:
        a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
    numerators = [k @ rho @ k.conj().T for k in kraus]
    traces = np.array([np.trace(numerator) for numerator in numerators])
    np.testing.assert_allclose(traces.imag, 0.0, atol=1e-12)
    expected_probabilities = traces.real
    assert np.all(expected_probabilities > 1e-10)
    np.testing.assert_allclose(expected_probabilities.sum(), 1.0, atol=1e-12)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rotation, _ = np.linalg.qr(z)
    y = np.array([[0.0, -1j], [1j, 0.0]])
    paulis = [y] if dim == 2 else [np.kron(np.eye(2), y), np.kron(y, np.eye(2)), np.kron(y, y)]
    for v in (np.eye(dim, dtype=complex), rotation):
        if state_kind == 'ket':
            state = Qobj(v @ psi, dims=[space_dims, [1]])
        else:
            state = Qobj(v @ rho @ v.conj().T, dims=[space_dims, space_dims])
        operators = [Qobj(v @ k @ v.conj().T, dims=[space_dims, space_dims]) for k in kraus]
        collapsed, probabilities = statistics(state, operators)
        assert len(collapsed) == 3
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
        nonselective = np.zeros((dim, dim), dtype=complex)
        for i, posterior in enumerate(collapsed):
            assert posterior.dims == state.dims
            reference = v @ numerators[i] @ v.conj().T / expected_probabilities[i]
            if state_kind == 'ket':
                vector = posterior.full().ravel()
                actual = np.outer(vector, vector.conj())
            else:
                actual = posterior.full()
            np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
            np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
            assert np.linalg.eigvalsh(actual).min() >= -1e-11
            for pauli in paulis:
                observed = np.vdot(vector, pauli @ vector) if state_kind == 'ket' else np.trace(pauli @ actual)
                np.testing.assert_allclose(observed, np.trace(pauli @ reference), rtol=1e-10, atol=1e-12)
            nonselective += probabilities[i] * actual
        np.testing.assert_allclose(nonselective, v @ sum(numerators) @ v.conj().T, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics], ids=['direct', 'dispatch'])
@pytest.mark.parametrize('state_kind', ['ket', 'mixed'])
def test_qsc_r1_complex_ket_measurements_equal_their_projectors_s4_2(statistics, state_kind):
    theta, phase = (0.47, 0.71)
    c, s = (np.cos(theta), np.sin(theta))
    unitary = np.array([[c, -s * np.exp(-1j * phase)], [s * np.exp(1j * phase), c]], dtype=complex)
    projectors = [np.outer(unitary[:, i], unitary[:, i].conj()) for i in range(2)]
    ket_ops = [Qobj(unitary[:, i] * np.exp(1j * angle)) for i, angle in enumerate([0.31, -0.52])]
    psi = np.array([0.6, 0.8 * np.exp(1.13j)])
    rho = np.outer(psi, psi.conj()) if state_kind == 'ket' else np.array([[0.62, 0.13 + 0.21j], [0.13 - 0.21j, 0.38]])
    state = Qobj(psi if state_kind == 'ket' else rho)
    expected_probabilities = [np.trace(p @ rho).real for p in projectors]
    y = np.array([[0.0, -1j], [1j, 0.0]])
    for operators in (ket_ops, [Qobj(p) for p in projectors]):
        collapsed, probabilities = statistics(state, operators)
        assert len(collapsed) == 2
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
        for posterior, reference in zip(collapsed, projectors):
            if state_kind == 'ket':
                vector = posterior.full().ravel()
                actual = np.outer(vector, vector.conj())
                observed_y = np.vdot(vector, y @ vector)
            else:
                actual = posterior.full()
                observed_y = np.trace(y @ actual)
            np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(observed_y, np.trace(y @ reference), atol=1e-12)

@pytest.mark.parametrize('statistics', [measurement_statistics_observable, measurement_statistics], ids=['direct', 'dispatch'])
@pytest.mark.parametrize('state_kind', ['ket', 'mixed'])
@pytest.mark.parametrize('gap', [0.0, 4e-07])
def test_qsc_r1_complex_observable_degenerate_subspace_statistics_s4_3(statistics, state_kind, gap):
    rng = np.random.default_rng(212)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary, _ = np.linalg.qr(z)
    spectrum = np.array([-1.7, -1.7 + gap, 0.45, 2.1])
    hamiltonian = unitary * spectrum @ unitary.conj().T
    op = Qobj(hamiltonian, dims=[[2, 2], [2, 2]])
    coefficients = np.sqrt([0.12, 0.21, 0.29, 0.38]) * np.exp(1j * np.array([0.0, 0.47, -0.83, 1.19]))
    psi = unitary @ coefficients
    rho = np.outer(psi, psi.conj())
    if state_kind == 'ket':
        state = Qobj(psi, dims=[[2, 2], [1]])
    else:
        rho = 0.64 * rho + 0.36 * np.eye(4) / 4
        state = Qobj(rho, dims=[[2, 2], [2, 2]])
    subspaces = [unitary[:, :2], unitary[:, 2:3], unitary[:, 3:4]]
    expected_projectors = [v @ v.conj().T for v in subspaces]
    expected_values = [spectrum[:2].mean(), spectrum[2], spectrum[3]]
    expected_probabilities = [np.trace(p @ rho).real for p in expected_projectors]
    tol = None if gap == 0.0 else 1e-05
    values, projectors, probabilities = statistics(state, op, tol=tol)
    np.testing.assert_allclose(values, expected_values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
    assert len(projectors) == 3
    for projector, reference, rank in zip(projectors, expected_projectors, [2, 1, 1]):
        actual = projector.full()
        assert projector.dims == op.dims
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(actual @ actual, actual, atol=1e-12)
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
        np.testing.assert_allclose(np.trace(actual), rank, atol=1e-12)
        np.testing.assert_allclose(hamiltonian @ actual, actual @ hamiltonian, atol=1e-12)
    np.testing.assert_allclose(sum((p.full() for p in projectors)), np.eye(4), atol=1e-12)
    np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
    if gap == 0.0:
        np.testing.assert_allclose(np.dot(values, probabilities), np.trace(hamiltonian @ rho).real, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('statistics', [measurement_statistics_povm, measurement_statistics], ids=['direct', 'dispatch'])
@pytest.mark.parametrize('state_kind', ['ket', 'mixed'])
def test_qsc_r1_povm_tolerance_preserves_indices_without_renormalizing_s4_4(statistics, state_kind):
    unitary = np.array([[0.0, np.exp(0.47j)], [np.exp(-0.83j), 0.0]], dtype=complex)
    weights = np.array([0.0, 2e-05, 0.27, 1.0 - 0.27 - 2e-05])
    operators = [Qobj(np.sqrt(w) * unitary) for w in weights]
    psi = np.array([0.6, 0.8 * np.exp(0.63j)])
    rho = np.outer(psi, psi.conj()) if state_kind == 'ket' else np.array([[0.62, 0.13 + 0.21j], [0.13 - 0.21j, 0.38]])
    state = Qobj(psi if state_kind == 'ket' else rho)
    reference = unitary @ rho @ unitary.conj().T
    y = np.array([[0.0, -1j], [1j, 0.0]])
    for tol in (1e-09, 0.0001):
        collapsed, probabilities = statistics(state, operators, tol=tol)
        expected_probabilities = np.where(weights >= tol, weights, 0.0)
        assert len(collapsed) == 4
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(sum(probabilities), expected_probabilities.sum(), atol=1e-12)
        for i, posterior in enumerate(collapsed):
            if weights[i] < tol:
                assert posterior is None
                assert probabilities[i] == 0.0
                continue
            if state_kind == 'ket':
                vector = posterior.full().ravel()
                actual = np.outer(vector, vector.conj())
                observed_y = np.vdot(vector, y @ vector)
            else:
                actual = posterior.full()
                observed_y = np.trace(y @ actual)
            np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(observed_y, np.trace(y @ reference), atol=1e-12)

@pytest.mark.parametrize('statistics', [measurement_statistics_observable, measurement_statistics], ids=['direct', 'dispatch'])
@pytest.mark.parametrize('state_kind', ['ket', 'mixed'])
@pytest.mark.parametrize('small_probability', [0.0, 2e-05])
def test_qsc_r1_observable_tolerance_omits_unlikely_spectral_outcomes_s4_5(statistics, state_kind, small_probability):
    c, s, phase = (np.sqrt(0.33), np.sqrt(0.67), 0.59)
    unitary = np.array([[c, -s * np.exp(-1j * phase)], [s * np.exp(1j * phase), c]])
    weights = np.array([small_probability, 1.0 - small_probability])
    op = Qobj(unitary * [-0.8, 1.4] @ unitary.conj().T)
    if state_kind == 'ket':
        amplitudes = np.sqrt(weights) * np.exp(1j * np.array([0.0, 0.43]))
        state = Qobj(unitary @ amplitudes)
    else:
        state = Qobj(unitary * weights @ unitary.conj().T)
    values, projectors, probabilities = statistics(state, op, tol=0.0001)
    np.testing.assert_allclose(values, [1.4], atol=1e-12)
    np.testing.assert_allclose(probabilities, [1.0 - small_probability], rtol=1e-10, atol=1e-12)
    assert len(projectors) == 1
    reference = np.outer(unitary[:, 1], unitary[:, 1].conj())
    np.testing.assert_allclose(projectors[0].full(), reference, rtol=1e-10, atol=1e-12)

def test_qsc_r1_probability_equal_to_tolerance_is_retained_s4_6():
    rho = np.array([[0.25, 0.125 + 0.0625j], [0.125 - 0.0625j, 0.75]], dtype=complex)
    state = Qobj(rho)
    unitary = np.array([[0.0, 1j], [1.0, 0.0]])
    operators = [Qobj(0.5 * unitary), Qobj(np.sqrt(0.75) * unitary)]
    reference = unitary @ rho @ unitary.conj().T
    for statistics in (measurement_statistics_povm, measurement_statistics):
        collapsed, probabilities = statistics(state, operators, tol=0.25)
        np.testing.assert_allclose(probabilities, [0.25, 0.75], atol=1e-12)
        assert len(collapsed) == 2
        for posterior in collapsed:
            np.testing.assert_allclose(posterior.full(), reference, rtol=1e-10, atol=1e-12)
    op = Qobj(np.diag([-1.0, 1.0]))
    for statistics in (measurement_statistics_observable, measurement_statistics):
        values, projectors, probabilities = statistics(state, op, tol=0.25)
        np.testing.assert_allclose(values, [-1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(probabilities, [0.25, 0.75], atol=1e-12)
        assert len(projectors) == 2
        np.testing.assert_allclose(projectors[0].full(), np.diag([1.0, 0.0]), atol=1e-12)
        np.testing.assert_allclose(projectors[1].full(), np.diag([0.0, 1.0]), atol=1e-12)

@pytest.mark.parametrize('measurement_kind', ['povm', 'observable'])
@pytest.mark.parametrize('state_kind', ['ket', 'mixed'])
@pytest.mark.parametrize('via_dispatch', [False, True])
def test_qsc_r1_sampling_uses_correct_probabilities_and_conditional_states_s4_7(monkeypatch, measurement_kind, state_kind, via_dispatch):
    rng = np.random.default_rng(731)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary, _ = np.linalg.qr(z)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    output_rotation, _ = np.linalg.qr(z)
    subspaces = [unitary[:, :2], unitary[:, 2:3], unitary[:, 3:4]]
    projectors = [v @ v.conj().T for v in subspaces]
    gap, tol = (4e-07, 1e-05)
    spectrum = np.array([-0.9, -0.9 + gap, 0.4, 1.8])
    observable = Qobj(unitary * spectrum @ unitary.conj().T, dims=[[2, 2], [2, 2]])
    coefficients = np.sqrt([0.14, 0.21, 0.27, 0.38]) * np.exp(1j * np.array([0.0, 0.37, -0.73, 1.13]))
    psi = unitary @ coefficients
    rho = np.outer(psi, psi.conj())
    if state_kind == 'ket':
        state = Qobj(psi, dims=[[2, 2], [1]])
    else:
        rho = 0.65 * rho + 0.35 * np.eye(4) / 4
        state = Qobj(rho, dims=[[2, 2], [2, 2]])
    if measurement_kind == 'povm':
        matrices = [output_rotation @ p for p in projectors]
        argument = [Qobj(k, dims=[[2, 2], [2, 2]]) for k in matrices]
        labels = [0, 1, 2]
        sampler = measure if via_dispatch else measure_povm
    else:
        matrices = projectors
        argument = observable
        labels = [spectrum[:2].mean(), spectrum[2], spectrum[3]]
        sampler = measure if via_dispatch else measure_observable
    numerators = [k @ rho @ k.conj().T for k in matrices]
    expected_probabilities = np.array([np.trace(numerator).real for numerator in numerators])
    np.testing.assert_allclose(expected_probabilities.sum(), 1.0, atol=1e-12)
    selected_indices = iter(range(3))
    requests = []

    def deterministic_choice(size, p):
        assert size == 3
        np.testing.assert_allclose(p, expected_probabilities, rtol=1e-10, atol=1e-12)
        selected = next(selected_indices)
        requests.append(selected)
        return selected
    monkeypatch.setattr(np.random, 'choice', deterministic_choice)
    y = np.kron(np.eye(2), np.array([[0.0, -1j], [1j, 0.0]]))
    nonselective = np.zeros((4, 4), dtype=complex)
    for i in range(3):
        value, posterior = sampler(state, argument, tol=tol)
        assert value == pytest.approx(labels[i], rel=1e-10, abs=1e-12)
        assert posterior.dims == state.dims
        reference = numerators[i] / expected_probabilities[i]
        if state_kind == 'ket':
            vector = posterior.full().ravel()
            actual = np.outer(vector, vector.conj())
            observed_y = np.vdot(vector, y @ vector)
        else:
            actual = posterior.full()
            observed_y = np.trace(y @ actual)
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
        np.testing.assert_allclose(observed_y, np.trace(y @ reference), rtol=1e-10, atol=1e-12)
        nonselective += expected_probabilities[i] * actual
        if measurement_kind == 'observable':
            repeat_values, repeat_projectors, repeat_probabilities = measurement_statistics_observable(posterior, observable, tol=tol)
            np.testing.assert_allclose(repeat_values, [labels[i]], rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(repeat_probabilities, [1.0], atol=1e-12)
            assert len(repeat_projectors) == 1
            np.testing.assert_allclose(repeat_projectors[0].full(), projectors[i], atol=1e-12)
    assert requests == [0, 1, 2]
    np.testing.assert_allclose(nonselective, sum(numerators), rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('case, error, message', [('non_qobj', TypeError, 'state must be a Qobj'), ('bra', ValueError, 'state must be a ket or a density matrix'), ('ket_dimension', ValueError, 'op and state dims should be compatible when state is a ket'), ('mixed_dimension', ValueError, 'op and state dims should match when state is a density matrix'), ('tensor_ket', ValueError, 'op and state dims should be compatible when state is a ket'), ('tensor_mixed', ValueError, 'op and state dims should match when state is a density matrix')])
def test_qsc_r1_public_apis_validate_state_types_and_hilbert_dimensions_s4_8(case, error, message):
    psi = np.array([0.6, 0.8 * np.exp(0.61j)])
    state = Qobj(psi)
    op = qeye(2)
    if case == 'non_qobj':
        state = psi.copy()
    elif case == 'bra':
        state = state.dag()
    elif case == 'ket_dimension':
        op = qeye(3)
    elif case == 'mixed_dimension':
        state = Qobj(np.outer(psi, psi.conj()))
        op = qeye(3)
    elif case == 'tensor_ket':
        state = Qobj(np.array([0.5, 0.5j, -0.5, 0.5]), dims=[[2, 2], [1]])
        op = qeye(4)
    elif case == 'tensor_mixed':
        state = Qobj(np.eye(4) / 4, dims=[[2, 2], [2, 2]])
        op = qeye(4)
    calls = [(measurement_statistics_observable, op), (measure_observable, op), (measurement_statistics_povm, [op]), (measure_povm, [op]), (measurement_statistics, op), (measurement_statistics, [op]), (measure, op), (measure, [op])]
    for api, argument in calls:
        with pytest.raises(error, match=message):
            api(state, argument)

def test_qsc_r1_observable_apis_reject_invalid_operator_types_s4_9():
    state = Qobj(np.array([0.6, 0.8 * np.exp(0.61j)]))
    for api in (measurement_statistics_observable, measure_observable):
        with pytest.raises(TypeError, match='op must be a Qobj'):
            api(state, np.eye(2))
    for api in (measurement_statistics_observable, measure_observable, measurement_statistics, measure):
        for invalid_op in (state, state.dag()):
            with pytest.raises(ValueError, match='op must be all operators or all kets'):
                api(state, invalid_op)

@pytest.mark.parametrize('api', [measurement_statistics_povm, measure_povm, measurement_statistics, measure])
def test_qsc_r1_povm_validates_operator_kinds_and_adjoint_completeness_s4_10(api):
    state = Qobj(np.array([0.6, 0.8 * np.exp(0.67j)]))
    for operators in ([qeye(2), state], [state.dag()]):
        with pytest.raises(ValueError, match='op must be all operators or all kets'):
            api(state, operators)
    involution = np.array([[1.0, 0.4 + 0.7j], [0.0, -1.0]])
    np.testing.assert_allclose(involution @ involution, np.eye(2), atol=1e-12)
    assert np.linalg.norm(involution.conj().T @ involution - np.eye(2)) > 0.1
    for operators in ([Qobj(involution)], [state]):
        with pytest.raises(ValueError, match='measurement operators must sum to identity'):
            api(state, operators)

def test_qsc_r1_nonhermitian_density_probabilities_raise_across_public_apis_s4_11():
    theta, phase = (0.43, 0.79)
    c, s = (np.cos(theta), np.sin(theta))
    unitary = np.array([[c, -s * np.exp(-1j * phase)], [s * np.exp(1j * phase), c]])
    rho = unitary @ np.diag([0.6 + 0.02j, 0.4 - 0.02j]) @ unitary.conj().T
    assert np.linalg.norm(rho - rho.conj().T) > 0.01
    state = Qobj(rho)
    op = Qobj(unitary * [-0.3, 1.1] @ unitary.conj().T)
    operators = [Qobj(np.outer(unitary[:, i], unitary[:, i].conj())) for i in range(2)]
    calls = [(measurement_statistics_observable, op), (measure_observable, op), (measurement_statistics_povm, operators), (measure_povm, operators), (measurement_statistics, op), (measurement_statistics, operators), (measure, op), (measure, operators)]
    for api, argument in calls:
        with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
            api(state, argument, tol=1e-06)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis
from qutip.measurement import measure, measure_observable, measure_povm, measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def test_qsc_r2_complex_povm_ket_and_density_matrix_against_numpy_s5_1():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    k0 = np.diag(np.sqrt([0.23, 0.78])) @ u
    k1 = np.diag(np.sqrt([0.77, 0.22])) @ u
    np.testing.assert_allclose(k0.conj().T @ k0 + k1.conj().T @ k1, np.eye(2), atol=1e-12)
    ops = [Qobj(k0), Qobj(k1)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    ket = Qobj(psi[:, None])
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    states = [(ket, np.outer(psi, psi.conj())), (Qobj(rho), rho)]
    for state, initial_density in states:
        collapsed, probabilities = measurement_statistics_povm(state, ops)
        dispatched, dispatched_probabilities = measurement_statistics(state, ops)
        expected_probabilities = [np.real(np.trace(k @ initial_density @ k.conj().T)) for k in (k0, k1)]
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(dispatched_probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-12)
        for i, k in enumerate((k0, k1)):
            expected_density = k @ initial_density @ k.conj().T / expected_probabilities[i]
            if state.isket:
                actual_density = collapsed[i].full() @ collapsed[i].full().conj().T
                dispatched_density = dispatched[i].full() @ dispatched[i].full().conj().T
            else:
                actual_density = collapsed[i].full()
                dispatched_density = dispatched[i].full()
            np.testing.assert_allclose(actual_density, expected_density, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(dispatched_density, expected_density, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_degenerate_subspaces_and_complex_state_s5_2():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    eigenvalues = np.array([-0.7, -0.7, 1.3, 1.3])
    observable = Qobj(u @ np.diag(eigenvalues) @ u.conj().T)
    reference_projectors = [u[:, :2] @ u[:, :2].conj().T, u[:, 2:] @ u[:, 2:].conj().T]
    psi = np.array([0.3, 0.5j, 0.4 * np.exp(0.37j), 0.7])
    psi /= np.linalg.norm(psi)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    for state, density in ((Qobj(psi[:, None]), np.outer(psi, psi.conj())), (Qobj(rho), rho)):
        values, projectors, probabilities = measurement_statistics_observable(state, observable)
        dispatched = measurement_statistics(state, observable)
        np.testing.assert_allclose(values, [-0.7, 1.3], atol=1e-07)
        np.testing.assert_allclose(dispatched[0], values, atol=1e-07)
        expected_probabilities = [np.real(np.trace(p @ density)) for p in reference_projectors]
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(dispatched[2], expected_probabilities, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sum(probabilities), 1.0, atol=1e-07)
        for actual, dispatched_projector, reference in zip(projectors, dispatched[1], reference_projectors):
            np.testing.assert_allclose(actual.full(), reference, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(dispatched_projector.full(), reference, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(actual.full() @ actual.full(), reference, atol=1e-07)

def test_qsc_r2_sampled_measurements_use_correct_conditional_states_s5_3(monkeypatch):
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    ket = Qobj(psi[:, None])
    rho = np.array([[0.65, 0.18 * np.exp(-0.47j)], [0.18 * np.exp(0.47j), 0.35]], dtype=complex)
    k0 = np.diag(np.sqrt([0.3, 0.8]))
    k1 = np.diag(np.sqrt([0.7, 0.2]))
    ops = [Qobj(k0), Qobj(k1)]
    observable = Qobj(np.array([[0, -1j], [1j, 0]]))
    y_projector = (np.eye(2) + observable.full()) / 2

    def select_second_outcome(count, p):
        assert count == 2
        np.testing.assert_allclose(sum(p), 1.0, atol=1e-07)
        assert 0 < p[1] < 1
        return 1
    monkeypatch.setattr(np.random, 'choice', select_second_outcome)
    for state, density in ((ket, np.outer(psi, psi.conj())), (Qobj(rho), rho)):
        expected = k1 @ density @ k1.conj().T
        expected /= np.trace(expected)
        for sampler in (measure_povm, measure):
            index, collapsed = sampler(state, ops)
            assert index == 1
            actual = collapsed.full() @ collapsed.full().conj().T if state.isket else collapsed.full()
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        expected = y_projector @ density @ y_projector
        expected /= np.trace(expected)
        for sampler in (measure_observable, measure):
            value, collapsed = sampler(state, observable)
            np.testing.assert_allclose(value, 1.0, atol=1e-07)
            actual = collapsed.full() @ collapsed.full().conj().T if state.isket else collapsed.full()
            np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_zero_probability_and_explicit_tolerance_boundaries_s5_4():
    p0 = basis(2, 0).proj()
    p1 = basis(2, 1).proj()
    for state in (basis(2, 0), p0):
        collapsed, probabilities = measurement_statistics_povm(state, [p0, p1])
        np.testing.assert_allclose(probabilities, [1.0, 0.0], atol=1e-12)
        assert collapsed[1] is None
        np.testing.assert_allclose(collapsed[0].full(), state.full(), atol=1e-12)
    psi = np.array([np.sqrt(0.04), np.sqrt(0.96) * np.exp(0.37j)])
    for state in (Qobj(psi[:, None]), Qobj(np.outer(psi, psi.conj()))):
        collapsed, probabilities = measurement_statistics_povm(state, [p0, p1], tol=0.05)
        np.testing.assert_allclose(probabilities, [0.0, 0.96], atol=1e-07)
        assert collapsed[0] is None
        expected = np.outer(psi, psi.conj()) if state.isket else state.full()
        expected = p1.full() @ expected @ p1.full() / 0.96
        actual = collapsed[1].full() @ collapsed[1].full().conj().T if state.isket else collapsed[1].full()
        np.testing.assert_allclose(actual, expected, atol=1e-07)
    near_degenerate = Qobj(np.diag([1.0, 1.0001]))
    values, projectors, probabilities = measurement_statistics_observable(Qobj(psi[:, None]), near_degenerate, tol=0.001)
    np.testing.assert_allclose(values, [1.00005], atol=1e-08)
    np.testing.assert_allclose(probabilities, [1.0], atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), atol=1e-07)

def test_qsc_r2_nonhermitian_density_rejected_for_complex_probabilities_s5_5():
    nonhermitian = Qobj(np.diag([0.5 + 0.1j, 0.5 - 0.1j]))
    p0 = basis(2, 0).proj()
    p1 = basis(2, 1).proj()
    with pytest.raises(TypeError, match='non-hermitian density matrix'):
        measurement_statistics_povm(nonhermitian, [p0, p1])
    with pytest.raises(TypeError, match='non-hermitian density matrix'):
        measurement_statistics_observable(nonhermitian, p0 - p1)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis
from qutip.measurement import measurement_statistics_observable, measurement_statistics_povm

def test_qsc_r2_povm_kets_and_invalid_input_contracts_s6_1():
    psi = Qobj(np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]]))
    ket_ops = [basis(2, 0), basis(2, 1)]
    operator_ops = [ket.proj() for ket in ket_ops]
    for state in (psi, psi.proj()):
        from_kets = measurement_statistics_povm(state, ket_ops)
        from_operators = measurement_statistics_povm(state, operator_ops)
        np.testing.assert_allclose(from_kets[1], [0.36, 0.64], atol=1e-07)
        np.testing.assert_allclose(from_kets[1], from_operators[1], atol=1e-07)
        for left, right in zip(from_kets[0], from_operators[0]):
            np.testing.assert_allclose(left.full(), right.full(), atol=1e-07)
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(psi, [np.eye(2)])
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_povm(psi, [operator_ops[0], ket_ops[1]])
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_povm(np.eye(2), operator_ops)
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_povm(psi.dag(), operator_ops)
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(psi, [operator_ops[0]])
    composite_op = Qobj(np.eye(4), dims=[[2, 2], [2, 2]])
    flat_ket = Qobj(np.array([[1], [0], [0], [0]]))
    flat_density = Qobj(np.diag([1, 0, 0, 0]))
    with pytest.raises(ValueError, match='dims should be compatible'):
        measurement_statistics_observable(flat_ket, composite_op)
    with pytest.raises(ValueError, match='dims should match'):
        measurement_statistics_observable(flat_density, composite_op)
