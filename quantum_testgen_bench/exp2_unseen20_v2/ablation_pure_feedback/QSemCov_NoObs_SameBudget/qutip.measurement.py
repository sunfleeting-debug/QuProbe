# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(42)

def test_povm_statistics_ket_computational_basis_s0_1():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert len(states) == 2
    assert len(probs) == 2
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)
    assert states[0].overlap(basis(2, 0)) == pytest.approx(1.0, abs=1e-12)
    assert states[1].overlap(basis(2, 1)) == pytest.approx(1.0, abs=1e-12)

def test_povm_statistics_ket_deterministic_s0_2():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[1] == pytest.approx(0.0, abs=1e-12)
    assert states[0] is not None
    assert states[1] is None

def test_povm_statistics_dm_s0_3():
    rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)
    assert states[0].tr() == pytest.approx(1.0, abs=1e-12)
    assert states[1].tr() == pytest.approx(1.0, abs=1e-12)
    assert expect(basis(2, 0).proj(), states[0]) == pytest.approx(1.0, abs=1e-12)

def test_povm_statistics_ket_operators_input_s0_4():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)

def test_povm_statistics_not_summing_to_identity_raises_s0_5():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_povm_statistics_incompatible_dims_raises_s0_6():
    psi = basis(3, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_observable_statistics_sigmaz_plus_s0_7():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(values) == 2
    assert values[0] == pytest.approx(-1.0, abs=1e-12)
    assert values[1] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)

def test_observable_statistics_sigmax_plus_s0_8():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(psi, sigmax())
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_observable_statistics_dm_s0_9():
    rho = ket2dm(basis(2, 0))
    values, projectors, probs = measurement_statistics_observable(rho, sigmaz())
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_observable_statistics_degenerate_s0_10():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(psi, qeye(2))
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert projectors[0].tr() == pytest.approx(2.0, abs=1e-12)

def test_observable_statistics_incompatible_dims_raises_s0_11():
    psi = basis(3, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, sigmaz())

def test_observable_statistics_non_qobj_raises_s0_12():
    psi = basis(2, 0)
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(2))

def test_measure_observable_deterministic_s0_13():
    psi = basis(2, 0)
    val, state = measure_observable(psi, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    assert state.overlap(basis(2, 0)) == pytest.approx(1.0, abs=1e-12)

def test_measure_observable_dm_deterministic_s0_14():
    rho = ket2dm(basis(2, 0))
    val, state = measure_observable(rho, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    assert state.tr() == pytest.approx(1.0, abs=1e-12)
    assert expect(basis(2, 0).proj(), state) == pytest.approx(1.0, abs=1e-12)

def test_measure_observable_random_returns_valid_s0_15():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    val, state = measure_observable(psi, sigmaz())
    assert val in (-1.0, 1.0)
    assert state.norm() == pytest.approx(1.0, abs=1e-12)

def test_measure_povm_deterministic_s0_16():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx == 0
    assert state.overlap(basis(2, 0)) == pytest.approx(1.0, abs=1e-12)

def test_measure_povm_random_valid_s0_17():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    assert state.norm() == pytest.approx(1.0, abs=1e-12)

def test_measure_povm_dm_s0_18():
    rho = ket2dm(basis(2, 0))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx == 0
    assert state.tr() == pytest.approx(1.0, abs=1e-12)

def test_measurement_statistics_dispatch_observable_s0_19():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics(psi, sigmaz())
    assert len(values) == 2
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)

def test_measurement_statistics_dispatch_povm_s0_20():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics(psi, ops)
    assert len(states) == 2
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)

def test_measure_dispatch_observable_s0_21():
    psi = basis(2, 0)
    val, state = measure(psi, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)

def test_measure_dispatch_povm_s0_22():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(psi, ops)
    assert idx == 0

def test_povm_statistics_tol_zero_probability_s0_23():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-10)
    assert probs[1] == 0.0
    assert states[1] is None

def test_observable_statistics_tol_s0_24():
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz(), tol=1e-10)
    assert len(values) == 1
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.fixture(autouse=True)
def _seed_s1():
    np.random.seed(42)

def test_povm_statistics_bell_state_s1_1():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    ops = [tensor(basis(2, 0).proj(), qeye(2)), tensor(basis(2, 1).proj(), qeye(2))]
    states, probs = measurement_statistics_povm(psi, ops)
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)
    assert states[0].overlap(tensor(basis(2, 0), basis(2, 0))) == pytest.approx(1.0, abs=1e-12)
    assert states[1].overlap(tensor(basis(2, 1), basis(2, 1))) == pytest.approx(1.0, abs=1e-12)

def test_observable_statistics_two_qubit_s1_2():
    psi = tensor(basis(2, 0), basis(2, 0))
    op = tensor(sigmaz(), qeye(2))
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_measure_observable_two_qubit_s1_3():
    psi = tensor(basis(2, 0), basis(2, 0))
    op = tensor(sigmaz(), qeye(2))
    val, state = measure_observable(psi, op)
    assert val == pytest.approx(1.0, abs=1e-12)
    assert state.norm() == pytest.approx(1.0, abs=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.fixture(autouse=True)
def _seed_s2():
    np.random.seed(42)

def test_verify_input_op_not_operator_raises_valueerror_s2_1():
    ket = basis(2, 0)
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(state, ket)

def test_verify_input_state_not_qobj_raises_typeerror_s2_2():
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable('not a qobj', op)

def test_verify_input_dm_dims_mismatch_raises_valueerror_s2_3():
    op = Qobj(np.eye(4), dims=[[4], [4]])
    state = ket2dm(basis(2, 0))
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(state, op)

def test_verify_input_state_neither_ket_nor_oper_raises_valueerror_s2_4():
    op = sigmaz()
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(bra, op)

def test_measurement_statistics_observable_complex_probability_real_part_s2_5():
    op = sigmaz()
    tol = 0.001
    nh = np.array([[1.0, 1e-06j], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=tol)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-06)
    assert not np.iscomplexobj(probabilities[0])

def test_measurement_statistics_observable_ket_basic_s2_6():
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert values == [1.0]
    assert probabilities == [pytest.approx(1.0)]
    assert projectors[0] == ket2dm(basis(2, 0))

def test_measurement_statistics_povm_dm_complex_trace_realified_s2_7():
    tol = 0.001
    nh = np.array([[1.0, 1e-06j], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    ops = [qeye(2)]
    collapsed, probs = measurement_statistics_povm(state, ops, tol=tol)
    assert len(collapsed) == 1
    assert probs[0] == pytest.approx(1.0, abs=1e-06)
    assert not np.iscomplexobj(probs[0])

def test_measurement_statistics_povm_dm_standard_s2_8():
    state = ket2dm(basis(2, 0))
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[0] == ket2dm(basis(2, 0))
    assert collapsed[1] is None

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.fixture(autouse=True)
def _seed_s3():
    np.random.seed(42)

def test_verify_input_op_not_operator_raises_valueerror_s3_1():
    ket = basis(2, 0)
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(state, ket)

def test_verify_input_state_not_qobj_raises_typeerror_s3_2():
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable('not a qobj', op)

def test_verify_input_dm_dims_mismatch_raises_valueerror_s3_3():
    op = Qobj(np.eye(4), dims=[[4], [4]])
    state = ket2dm(basis(2, 0))
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(state, op)

def test_verify_input_state_neither_ket_nor_oper_raises_valueerror_s3_4():
    op = sigmaz()
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(bra, op)

def test_measurement_statistics_observable_nonhermitian_dm_raises_s3_5():
    op = sigmaz()
    nh = np.array([[1.0 + 0.5j, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, op)

def test_measurement_statistics_observable_complex_probability_real_part_s3_6():
    op = sigmaz()
    tol = 0.001
    nh = np.array([[1.0 + 1e-06j, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=tol)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-06)
    assert not np.iscomplexobj(probabilities[0])

def test_measurement_statistics_observable_ket_basic_s3_7():
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert values == [1.0]
    assert probabilities == [pytest.approx(1.0)]
    assert projectors[0] == ket2dm(basis(2, 0))

def test_measurement_statistics_povm_dm_nonhermitian_raises_s3_8():
    nh = np.array([[1.0 + 0.5j, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    ops = [qeye(2)]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(state, ops)

def test_measurement_statistics_povm_dm_complex_trace_realified_s3_9():
    tol = 0.001
    nh = np.array([[1.0 + 1e-06j, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    ops = [qeye(2)]
    collapsed, probs = measurement_statistics_povm(state, ops, tol=tol)
    assert len(collapsed) == 1
    assert probs[0] == pytest.approx(1.0, abs=1e-06)
    assert not np.iscomplexobj(probs[0])

def test_measurement_statistics_povm_dm_standard_s3_10():
    state = ket2dm(basis(2, 0))
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[0] == ket2dm(basis(2, 0))
    assert collapsed[1] is None

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_noobs_r1_povm_ket_complex_phase_exact_s4_1():
    """POVM on complex-phase ket: exact probabilities and collapsed states."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(state, [P0, P1])
    expected_p0 = abs(psi[0]) ** 2
    expected_p1 = abs(psi[1]) ** 2
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    v0 = states[0].full().ravel()
    proj0 = np.outer(v0, v0.conj())
    np.testing.assert_allclose(proj0, np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-09, atol=1e-12)
    v1 = states[1].full().ravel()
    proj1 = np.outer(v1, v1.conj())
    np.testing.assert_allclose(proj1, np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_dm_complex_offdiag_exact_s4_2():
    """POVM on complex non-diagonal density matrix: exact probabilities."""
    rho = _complex_rho(seed=7, d=2)
    rho_np = rho.full()
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    expected_p0 = np.real(rho_np[0, 0])
    expected_p1 = np.real(rho_np[1, 1])
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    s0 = states[0].full()
    np.testing.assert_allclose(s0, np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-09, atol=1e-12)
    s1 = states[1].full()
    np.testing.assert_allclose(s1, np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_ket_operators_exact_s4_3():
    """POVM given as kets: E_i = |k_i><k_i|, exact probabilities."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    k0 = Qobj(np.array([1, 0], dtype=complex).reshape(-1, 1), dims=[[2], [1]])
    k1 = Qobj(np.array([0, 1], dtype=complex).reshape(-1, 1), dims=[[2], [1]])
    states, probs = measurement_statistics_povm(state, [k0, k1])
    np.testing.assert_allclose(probs, [abs(psi[0]) ** 2, abs(psi[1]) ** 2], rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_observable_complex_ket_exact_s4_4():
    """Observable measurement on complex ket: exact eigenvalues/probs."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sorted(values), [1.0, 3.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    vp = dict(zip(values, probs))
    np.testing.assert_allclose(vp[1.0], abs(psi[0]) ** 2, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(vp[3.0], abs(psi[1]) ** 2, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_observable_sigmay_complex_ket_s4_5():
    """sigmay observable on complex ket: exact probabilities from <Y>."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    values, projectors, probs = measurement_statistics_observable(state, sigmay())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    vp = dict(zip(values, probs))
    y_exp = expect(sigmay(), state)
    np.testing.assert_allclose(vp[1.0] - vp[-1.0], np.real(y_exp), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_observable_dm_complex_exact_s4_6():
    """Observable measurement on complex density matrix: exact probs."""
    rho = _complex_rho(seed=11, d=2)
    rho_np = rho.full()
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    vp = dict(zip(values, probs))
    np.testing.assert_allclose(vp[1.0], np.real(rho_np[0, 0]), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(vp[3.0], np.real(rho_np[1, 1]), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_observable_returns_valid_state_s4_7():
    """measure_observable returns eigenvalue and normalized collapsed state."""
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    val, new_state = measure_observable(state, op)
    assert val in (1.0, 3.0)
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-09, atol=1e-12)
    v = new_state.full().ravel()
    np.testing.assert_allclose(op.full() @ v, val * v, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_returns_valid_state_s4_8():
    """measure_povm returns index and normalized collapsed state."""
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(state, [P0, P1])
    assert idx in (0, 1)
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measurement_statistics_dispatch_s4_9():
    """measurement_statistics dispatches to observable vs povm correctly."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    res_obs = measurement_statistics(state, op)
    assert len(res_obs) == 3
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    res_povm = measurement_statistics(state, [P0, P1])
    assert len(res_povm) == 2

def test_qsc_noobs_r1_measure_dispatch_s4_10():
    """measure dispatches to observable vs povm correctly."""
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    val, new_state = measure(state, op)
    assert val in (1.0, 3.0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state2 = measure(state, [P0, P1])
    assert idx in (0, 1)

def test_qsc_noobs_r1_observable_degenerate_subspace_s4_11():
    """Degenerate observable: projectors combine degenerate eigenspaces."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    op = qeye(2)
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2, dtype=complex), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_observable_partial_degeneracy_s4_12():
    """Observable with 2-fold degeneracy in d=3."""
    rng = np.random.default_rng(3)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    op = Qobj(np.diag([2.0, 2.0, 5.0]).astype(complex), dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sorted(values), [2.0, 5.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    vp = dict(zip(values, probs))
    expected_p2 = abs(v[0]) ** 2 + abs(v[1]) ** 2
    expected_p5 = abs(v[2]) ** 2
    np.testing.assert_allclose(vp[2.0], expected_p2, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(vp[5.0], expected_p5, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_not_summing_to_identity_raises_s4_13():
    """POVM operators not summing to identity must raise ValueError."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, [P0, P1])

def test_qsc_noobs_r1_verify_input_type_errors_s4_14():
    """_verify_input raises TypeError for non-Qobj inputs."""
    from qutip.measurement import _verify_input
    with pytest.raises(TypeError):
        _verify_input('not a qobj', basis(2))
    with pytest.raises(TypeError):
        _verify_input(sigmax(), 'not a qobj')

def test_qsc_noobs_r1_verify_input_dim_mismatch_s4_15():
    """_verify_input raises ValueError for incompatible dims."""
    from qutip.measurement import _verify_input
    op = Qobj(np.eye(3, dtype=complex), dims=[[3], [3]])
    state = basis(2, 0)
    with pytest.raises(ValueError):
        _verify_input(op, state)

def test_qsc_noobs_r1_verify_input_non_oper_s4_16():
    """_verify_input raises ValueError for non-operator op."""
    from qutip.measurement import _verify_input
    ket = basis(2, 0)
    with pytest.raises(ValueError):
        _verify_input(ket, basis(2, 0))

def test_qsc_noobs_r1_povm_three_outcome_complex_s4_17():
    """Three-outcome POVM on complex qutrit state."""
    rng = np.random.default_rng(5)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    states, probs = measurement_statistics_povm(state, ops)
    expected = [abs(v[i]) ** 2 for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_dm_three_outcome_complex_s4_18():
    """Three-outcome POVM on complex qutrit density matrix."""
    rho = _complex_rho(seed=13, d=3)
    rho_np = rho.full()
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    states, probs = measurement_statistics_povm(rho, ops)
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_tol_zero_probability_s4_19():
    """POVM with zero-probability outcome returns None state and 0 prob."""
    psi = np.array([1.0, 0.0], dtype=complex)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(state, [P0, P1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(probs[1], 0.0, rtol=1e-09, atol=1e-12)
    assert states[1] is None

def test_qsc_noobs_r1_observable_zero_probability_outcome_s4_20():
    """Observable with zero-probability eigenvalue is excluded."""
    psi = np.array([1.0, 0.0], dtype=complex)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_observable_dm_s4_21():
    """measure_observable on density matrix returns valid collapsed state."""
    np.random.seed(42)
    rho = _complex_rho(seed=23, d=2)
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    val, new_state = measure_observable(rho, op)
    assert val in (1.0, 3.0)
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-09, atol=1e-12)
    s = new_state.full()
    np.testing.assert_allclose(s @ s, s, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_dm_s4_22():
    """measure_povm on density matrix returns valid collapsed state."""
    np.random.seed(42)
    rho = _complex_rho(seed=29, d=2)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(rho, [P0, P1])
    assert idx in (0, 1)
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_ket_operators_rank1_s4_23():
    """POVM with rank-1 operators (kets) on complex state."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    k0 = Qobj(np.array([1, 0], dtype=complex).reshape(-1, 1), dims=[[2], [1]])
    k1 = Qobj(np.array([0, 1], dtype=complex).reshape(-1, 1), dims=[[2], [1]])
    states, probs = measurement_statistics_povm(state, [k0, k1])
    np.testing.assert_allclose(probs, [abs(psi[0]) ** 2, abs(psi[1]) ** 2], rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_observable_sigmax_complex_ket_s4_24():
    """sigmax observable on complex ket: exact probabilities."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    values, projectors, probs = measurement_statistics_observable(state, sigmax())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    vp = dict(zip(values, probs))
    x_exp = expect(sigmax(), state)
    np.testing.assert_allclose(vp[1.0] - vp[-1.0], np.real(x_exp), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_observable_sigmaz_complex_ket_s4_25():
    """sigmaz observable on complex ket: exact probabilities."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-09, atol=1e-12)
    vp = dict(zip(values, probs))
    np.testing.assert_allclose(vp[1.0], abs(psi[0]) ** 2, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(vp[-1.0], abs(psi[1]) ** 2, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_complex_unitary_operators_s4_26():
    """POVM with complex unitary-transformed projectors."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    U = _complex_unitary(seed=31, d=2)
    U_np = U.full()
    P0 = Qobj(U_np @ np.diag([1.0, 0.0]) @ U_np.conj().T, dims=[[2], [2]])
    P1 = Qobj(U_np @ np.diag([0.0, 1.0]) @ U_np.conj().T, dims=[[2], [2]])
    states, probs = measurement_statistics_povm(state, [P0, P1])
    expected_p0 = abs(np.vdot(U_np[:, 0], psi)) ** 2
    expected_p1 = abs(np.vdot(U_np[:, 1], psi)) ** 2
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measurement_statistics_observable_returns_projectors_s4_27():
    """Projectors returned by measurement_statistics_observable are valid."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    for P in projectors:
        P_np = P.full()
        np.testing.assert_allclose(P_np @ P_np, P_np, rtol=1e-09, atol=1e-12)
        np.testing.assert_allclose(P_np, P_np.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_ket_operators_rank1_three_outcome_s4_28():
    """Three-outcome rank-1 POVM on complex qutrit state."""
    rng = np.random.default_rng(37)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(e.reshape(-1, 1), dims=[[3], [1]]))
    states, probs = measurement_statistics_povm(state, ops)
    expected = [abs(v[i]) ** 2 for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_observable_dm_complex_s4_29():
    """measure_observable on complex density matrix: valid output."""
    np.random.seed(42)
    rho = _complex_rho(seed=41, d=2)
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    val, new_state = measure_observable(rho, op)
    assert val in (1.0, 3.0)
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_dm_complex_s4_30():
    """measure_povm on complex density matrix: valid output."""
    np.random.seed(42)
    rho = _complex_rho(seed=43, d=2)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(rho, [P0, P1])
    assert idx in (0, 1)
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measurement_statistics_povm_ket_direct_s4_31():
    """Direct call to _measurement_statistics_povm_ket with complex state."""
    from qutip.measurement import _measurement_statistics_povm_ket
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = _measurement_statistics_povm_ket(state, [P0, P1])
    np.testing.assert_allclose(probs, [abs(psi[0]) ** 2, abs(psi[1]) ** 2], rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measurement_statistics_povm_dm_direct_s4_32():
    """Direct call to _measurement_statistics_povm_dm with complex rho."""
    from qutip.measurement import _measurement_statistics_povm_dm
    rho = _complex_rho(seed=47, d=2)
    rho_np = rho.full()
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = _measurement_statistics_povm_dm(rho, [P0, P1])
    np.testing.assert_allclose(probs, [np.real(rho_np[0, 0]), np.real(rho_np[1, 1])], rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_ket_operators_rank1_three_outcome_dm_s4_33():
    """Three-outcome rank-1 POVM on complex qutrit density matrix."""
    rho = _complex_rho(seed=53, d=3)
    rho_np = rho.full()
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(e.reshape(-1, 1), dims=[[3], [1]]))
    states, probs = measurement_statistics_povm(rho, ops)
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_complex_unitary_operators_dm_s4_34():
    """POVM with complex unitary-transformed projectors on density matrix."""
    rho = _complex_rho(seed=67, d=2)
    rho_np = rho.full()
    U = _complex_unitary(seed=71, d=2)
    U_np = U.full()
    P0 = Qobj(U_np @ np.diag([1.0, 0.0]) @ U_np.conj().T, dims=[[2], [2]])
    P1 = Qobj(U_np @ np.diag([0.0, 1.0]) @ U_np.conj().T, dims=[[2], [2]])
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    expected_p0 = np.real(np.vdot(U_np[:, 0], rho_np @ U_np[:, 0]))
    expected_p1 = np.real(np.vdot(U_np[:, 1], rho_np @ U_np[:, 1]))
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_observable_returns_eigenstate_s4_35():
    """measure_observable returns an eigenstate of the observable."""
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    op = Qobj(np.diag([1.0, 3.0]).astype(complex), dims=[[2], [2]])
    val, new_state = measure_observable(state, op)
    v = new_state.full().ravel()
    np.testing.assert_allclose(op.full() @ v, val * v, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_returns_valid_state_dm_s4_36():
    """measure_povm on density matrix returns valid collapsed state."""
    np.random.seed(42)
    rho = _complex_rho(seed=73, d=2)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(rho, [P0, P1])
    assert idx in (0, 1)
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measurement_statistics_povm_ket_direct_three_outcome_s4_37():
    """Direct call to _measurement_statistics_povm_ket with qutrit state."""
    from qutip.measurement import _measurement_statistics_povm_ket
    rng = np.random.default_rng(79)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    states, probs = _measurement_statistics_povm_ket(state, ops)
    expected = [abs(v[i]) ** 2 for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measurement_statistics_povm_dm_direct_three_outcome_s4_38():
    """Direct call to _measurement_statistics_povm_dm with qutrit rho."""
    from qutip.measurement import _measurement_statistics_povm_dm
    rho = _complex_rho(seed=83, d=3)
    rho_np = rho.full()
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    states, probs = _measurement_statistics_povm_dm(rho, ops)
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_complex_unitary_operators_three_dim_s4_39():
    """POVM with complex unitary-transformed projectors on qutrit state."""
    rng = np.random.default_rng(101)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    U = _complex_unitary(seed=103, d=3)
    U_np = U.full()
    ops = []
    for i in range(3):
        D = np.zeros((3, 3), dtype=complex)
        D[i, i] = 1.0
        ops.append(Qobj(U_np @ D @ U_np.conj().T, dims=[[3], [3]]))
    states, probs = measurement_statistics_povm(state, ops)
    expected = [abs(np.vdot(U_np[:, i], v)) ** 2 for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_observable_returns_eigenstate_three_dim_s4_40():
    """measure_observable on qutrit returns an eigenstate of the observable."""
    np.random.seed(42)
    rng = np.random.default_rng(107)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    op = Qobj(np.diag([1.0, 2.0, 3.0]).astype(complex), dims=[[3], [3]])
    val, new_state = measure_observable(state, op)
    assert val in (1.0, 2.0, 3.0)
    v_new = new_state.full().ravel()
    np.testing.assert_allclose(op.full() @ v_new, val * v_new, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_returns_valid_state_three_dim_s4_41():
    """measure_povm on qutrit returns valid collapsed state."""
    np.random.seed(42)
    rng = np.random.default_rng(109)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    idx, new_state = measure_povm(state, ops)
    assert idx in (0, 1, 2)
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measurement_statistics_dispatch_three_dim_s4_42():
    """measurement_statistics dispatches correctly for qutrit."""
    rng = np.random.default_rng(113)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    op = Qobj(np.diag([1.0, 2.0, 3.0]).astype(complex), dims=[[3], [3]])
    res_obs = measurement_statistics(state, op)
    assert len(res_obs) == 3
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    res_povm = measurement_statistics(state, ops)
    assert len(res_povm) == 2

def test_qsc_noobs_r1_measure_dispatch_three_dim_s4_43():
    """measure dispatches correctly for qutrit."""
    np.random.seed(42)
    rng = np.random.default_rng(127)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    op = Qobj(np.diag([1.0, 2.0, 3.0]).astype(complex), dims=[[3], [3]])
    val, new_state = measure(state, op)
    assert val in (1.0, 2.0, 3.0)
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    idx, new_state2 = measure(state, ops)
    assert idx in (0, 1, 2)

def test_qsc_noobs_r1_povm_ket_operators_rank1_three_outcome_dm_three_dim_s4_44():
    """Three-outcome rank-1 POVM on complex qutrit density matrix."""
    rho = _complex_rho(seed=131, d=3)
    rho_np = rho.full()
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(e.reshape(-1, 1), dims=[[3], [1]]))
    states, probs = measurement_statistics_povm(rho, ops)
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_povm_complex_unitary_operators_dm_three_dim_s4_45():
    """POVM with complex unitary-transformed projectors on qutrit density matrix."""
    rho = _complex_rho(seed=149, d=3)
    rho_np = rho.full()
    U = _complex_unitary(seed=151, d=3)
    U_np = U.full()
    ops = []
    for i in range(3):
        D = np.zeros((3, 3), dtype=complex)
        D[i, i] = 1.0
        ops.append(Qobj(U_np @ D @ U_np.conj().T, dims=[[3], [3]]))
    states, probs = measurement_statistics_povm(rho, ops)
    expected = [np.real(np.vdot(U_np[:, i], rho_np @ U_np[:, i])) for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_observable_returns_eigenstate_dm_three_dim_s4_46():
    """measure_observable on qutrit density matrix returns valid state."""
    np.random.seed(42)
    rho = _complex_rho(seed=157, d=3)
    op = Qobj(np.diag([1.0, 2.0, 3.0]).astype(complex), dims=[[3], [3]])
    val, new_state = measure_observable(rho, op)
    assert val in (1.0, 2.0, 3.0)
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_returns_valid_state_dm_three_dim_s4_47():
    """measure_povm on qutrit density matrix returns valid state."""
    np.random.seed(42)
    rho = _complex_rho(seed=163, d=3)
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    idx, new_state = measure_povm(rho, ops)
    assert idx in (0, 1, 2)
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measurement_statistics_povm_ket_direct_three_outcome_three_dim_s4_48():
    """Direct call to _measurement_statistics_povm_ket with qutrit state."""
    from qutip.measurement import _measurement_statistics_povm_ket
    rng = np.random.default_rng(167)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    states, probs = _measurement_statistics_povm_ket(state, ops)
    expected = [abs(v[i]) ** 2 for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_measurement_statistics_povm_dm_direct_three_outcome_three_dim_s4_49():
    """Direct call to _measurement_statistics_povm_dm with qutrit rho."""
    from qutip.measurement import _measurement_statistics_povm_dm
    rho = _complex_rho(seed=173, d=3)
    rho_np = rho.full()
    ops = []
    for i in range(3):
        e = np.zeros(3, dtype=complex)
        e[i] = 1.0
        ops.append(Qobj(np.outer(e, e.conj()), dims=[[3], [3]]))
    states, probs = _measurement_statistics_povm_dm(rho, ops)
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _match_prob(values, probs, target, expected, rtol=1e-09, atol=1e-12):
    """Find the probability corresponding to eigenvalue `target` (up to tolerance)."""
    values = np.asarray(values, dtype=complex)
    probs = np.asarray(probs, dtype=float)
    idx = int(np.argmin(np.abs(values - target)))
    assert abs(values[idx] - target) < 1e-06, f'no eigenvalue close to {target}; got {values}'
    np.testing.assert_allclose(probs[idx], expected, rtol=rtol, atol=atol)

def test_qsc_noobs_r1_observable_complex_unitary_basis_s5_1():
    """Observable measurement in a complex unitary basis."""
    rng = np.random.default_rng(17)
    v = rng.normal(size=2) + 1j * rng.normal(size=2)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[2], [1]])
    U = _complex_unitary_s5(seed=19, d=2)
    D = np.diag([1.0, 3.0]).astype(complex)
    op_np = U.full() @ D @ U.full().conj().T
    op = Qobj(op_np, dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sorted(values), [1.0, 3.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    U_np = U.full()
    expected_p1 = abs(np.vdot(U_np[:, 0], v)) ** 2
    expected_p3 = abs(np.vdot(U_np[:, 1], v)) ** 2
    _match_prob(values, probs, 1.0, expected_p1)
    _match_prob(values, probs, 3.0, expected_p3)

def test_qsc_noobs_r1_observable_complex_unitary_basis_dm_s5_2():
    """Observable measurement in complex unitary basis on density matrix."""
    rho = _complex_rho_s5(seed=59, d=2)
    rho_np = rho.full()
    U = _complex_unitary_s5(seed=61, d=2)
    U_np = U.full()
    D = np.diag([1.0, 3.0]).astype(complex)
    op_np = U_np @ D @ U_np.conj().T
    op = Qobj(op_np, dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sorted(values), [1.0, 3.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    expected_p1 = np.real(np.vdot(U_np[:, 0], rho_np @ U_np[:, 0]))
    expected_p3 = np.real(np.vdot(U_np[:, 1], rho_np @ U_np[:, 1]))
    _match_prob(values, probs, 1.0, expected_p1)
    _match_prob(values, probs, 3.0, expected_p3)

def test_qsc_noobs_r1_observable_complex_unitary_basis_three_dim_s5_3():
    """Observable measurement in complex unitary basis on qutrit state."""
    rng = np.random.default_rng(89)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    v = v / np.linalg.norm(v)
    state = Qobj(v.reshape(-1, 1), dims=[[3], [1]])
    U = _complex_unitary_s5(seed=97, d=3)
    U_np = U.full()
    D = np.diag([1.0, 2.0, 3.0]).astype(complex)
    op_np = U_np @ D @ U_np.conj().T
    op = Qobj(op_np, dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sorted(values), [1.0, 2.0, 3.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    for i, val in enumerate([1.0, 2.0, 3.0]):
        expected_p = abs(np.vdot(U_np[:, i], v)) ** 2
        _match_prob(values, probs, val, expected_p)

def test_qsc_noobs_r1_observable_complex_unitary_basis_dm_three_dim_s5_4():
    """Observable measurement in complex unitary basis on qutrit density matrix."""
    rho = _complex_rho_s5(seed=137, d=3)
    rho_np = rho.full()
    U = _complex_unitary_s5(seed=139, d=3)
    U_np = U.full()
    D = np.diag([1.0, 2.0, 3.0]).astype(complex)
    op_np = U_np @ D @ U_np.conj().T
    op = Qobj(op_np, dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sorted(values), [1.0, 2.0, 3.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    for i, val in enumerate([1.0, 2.0, 3.0]):
        expected_p = np.real(np.vdot(U_np[:, i], rho_np @ U_np[:, i]))
        _match_prob(values, probs, val, expected_p)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s6(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s6(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s6(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_noobs_r2_povm_dm_complex_exact_s6_1():
    """POVM on complex density matrix: exact probabilities and collapsed states."""
    rho = _complex_rho_s6(seed=2, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    p0 = np.real(rho_np[0, 0])
    p1 = np.real(rho_np[1, 1])
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(states[0].full(), basis(2, 0).proj().full(), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(states[1].full(), basis(2, 1).proj().full(), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_zero_probability_path_s6_2():
    """POVM with a zero-probability outcome: collapsed state is None, prob 0."""
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[1] == 0.0
    assert states[1] is None
    np.testing.assert_allclose(states[0].full(), basis(2, 0).full(), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_dm_zero_probability_path_s6_3():
    """POVM on density matrix with zero-probability outcome."""
    rho = ket2dm(basis(2, 0))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[1] == 0.0
    assert states[1] is None

def test_qsc_noobs_r2_povm_non_identity_raises_s6_4():
    """POVM operators not summing to identity must raise ValueError."""
    psi = basis(2, 0)
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_povm_verify_input_dims_mismatch_s6_5():
    """_verify_input contract: dims mismatch raises ValueError."""
    psi = basis(3, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_observable_complex_ket_exact_s6_6():
    """Observable measurement on complex ket: exact eigenvalues/probs."""
    psi = _complex_ket_s6(seed=4, d=2)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-09, atol=1e-12)
    p0 = abs(psi.full()[0, 0]) ** 2
    p1 = abs(psi.full()[1, 0]) ** 2
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    proj_np = [p.full() for p in projectors]
    for P in proj_np:
        assert np.isclose(np.trace(P), 1.0, atol=1e-09)
        np.testing.assert_allclose(P @ P, P, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_complex_dm_exact_s6_7():
    """Observable measurement on complex density matrix: exact probs."""
    rho = _complex_rho_s6(seed=5, d=2)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(rho, op)
    rho_np = rho.full()
    p0 = np.real(rho_np[0, 0])
    p1 = np.real(rho_np[1, 1])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_z = np.real(np.trace(rho_np @ sigmaz().full()))
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_z, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_degenerate_s6_8():
    """Degenerate observable: identity has single eigenvalue 1 with full projector."""
    psi = _complex_ket_s6(seed=6, d=2)
    op = qeye(2)
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_zero_probability_path_s6_9():
    """Observable with zero-probability eigenvalue: not included in output."""
    psi = basis(2, 0)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_qsc_noobs_r2_measure_observable_deterministic_s6_10():
    """measure_observable on eigenstate returns deterministic result."""
    np.random.seed(42)
    psi = basis(2, 0)
    val, state = measure_observable(psi, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(state.full(), basis(2, 0).full(), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_observable_dm_s6_11():
    """measure_observable on density matrix eigenstate."""
    np.random.seed(42)
    rho = ket2dm(basis(2, 1))
    val, state = measure_observable(rho, sigmaz())
    assert val == pytest.approx(-1.0, abs=1e-12)
    np.testing.assert_allclose(state.full(), ket2dm(basis(2, 1)).full(), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_povm_deterministic_s6_12():
    """measure_povm on eigenstate returns deterministic index and state."""
    np.random.seed(42)
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx == 0
    np.testing.assert_allclose(state.full(), basis(2, 0).full(), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_povm_dm_deterministic_s6_13():
    """measure_povm on density matrix eigenstate."""
    np.random.seed(42)
    rho = ket2dm(basis(2, 1))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx == 1
    np.testing.assert_allclose(state.full(), ket2dm(basis(2, 1)).full(), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measurement_statistics_dispatch_observable_s6_14():
    """measurement_statistics dispatches to observable when ops is Qobj."""
    psi = _complex_ket_s6(seed=7, d=2)
    res = measurement_statistics(psi, sigmaz())
    values, projectors, probs = res
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    assert len(values) == len(projectors) == len(probs)

def test_qsc_noobs_r2_measurement_statistics_dispatch_povm_s6_15():
    """measurement_statistics dispatches to povm when ops is list."""
    psi = _complex_ket_s6(seed=8, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    res = measurement_statistics(psi, ops)
    states, probs = res
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_dispatch_observable_s6_16():
    """measure dispatches to measure_observable when ops is Qobj."""
    np.random.seed(42)
    psi = basis(2, 0)
    val, state = measure(psi, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)

def test_qsc_noobs_r2_measure_dispatch_povm_s6_17():
    """measure dispatches to measure_povm when ops is list."""
    np.random.seed(42)
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(psi, ops)
    assert idx == 0

def test_qsc_noobs_r2_povm_complex_phase_rich_dm_s6_18():
    """POVM on phase-rich complex density matrix: exact probabilities."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(probs, [0.36, 0.64], rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_general_complex_povm_s6_19():
    """POVM with non-trivial complex POVM elements (not just projectors)."""
    psi = _complex_ket_s6(seed=9, d=2)
    U = _complex_unitary_s6(seed=10, d=2)
    M0 = U * basis(2, 0).proj() * U.dag()
    M1 = U * basis(2, 1).proj() * U.dag()
    ops = [M0, M1]
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full()
    p0 = np.real((psi_np.conj().T @ M0.full() @ psi_np)[0, 0])
    p1 = np.real((psi_np.conj().T @ M1.full() @ psi_np)[0, 0])
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_complex_phase_rich_s6_20():
    """Observable measurement on phase-rich ket: exact probabilities."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(-1, 1), dims=[[2], [1]])
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_z = np.real(psi.full().conj().T @ sigmaz().full() @ psi.full())[0, 0]
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_z, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_sigmax_complex_ket_s6_21():
    """Observable measurement with sigmax on complex ket."""
    psi = _complex_ket_s6(seed=11, d=2)
    values, projectors, probs = measurement_statistics_observable(psi, sigmax())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_x = np.real(psi.full().conj().T @ sigmax().full() @ psi.full())[0, 0]
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_x, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_sigmay_complex_ket_s6_22():
    """Observable measurement with sigmay on complex ket (odd Y)."""
    psi = _complex_ket_s6(seed=12, d=2)
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_y = np.real(psi.full().conj().T @ sigmay().full() @ psi.full())[0, 0]
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_y, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_non_commuting_pair_s6_23():
    """Non-commuting observables: measurement statistics differ appropriately."""
    psi = _complex_ket_s6(seed=13, d=2)
    vx, px, prx = measurement_statistics_observable(psi, sigmax())
    vy, py, pry = measurement_statistics_observable(psi, sigmay())
    np.testing.assert_allclose(sum(prx), 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(pry), 1.0, rtol=1e-09, atol=1e-12)
    exp_x = np.real(psi.full().conj().T @ sigmax().full() @ psi.full())[0, 0]
    exp_y = np.real(psi.full().conj().T @ sigmay().full() @ psi.full())[0, 0]
    np.testing.assert_allclose(sum((v * p for v, p in zip(vx, prx))), exp_x, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum((v * p for v, p in zip(vy, pry))), exp_y, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_three_outcome_complex_s6_24():
    """Three-outcome POVM on complex ket: exact probabilities."""
    psi = _complex_ket_s6(seed=14, d=3)
    ops = [basis(3, 0).proj(), basis(3, 1).proj(), basis(3, 2).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full()
    expected = [abs(psi_np[i, 0]) ** 2 for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_three_outcome_dm_complex_s6_25():
    """Three-outcome POVM on complex density matrix."""
    rho = _complex_rho_s6(seed=15, d=3)
    ops = [basis(3, 0).proj(), basis(3, 1).proj(), basis(3, 2).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_three_level_complex_s6_26():
    """Observable measurement on 3-level complex ket."""
    psi = _complex_ket_s6(seed=16, d=3)
    op = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    psi_np = psi.full()
    expected_probs = [abs(psi_np[i, 0]) ** 2 for i in range(3)]
    order = np.argsort([1.0, 2.0, 3.0])
    np.testing.assert_allclose(sorted(probs), sorted(expected_probs), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_observable_complex_ket_statistical_s6_27():
    """measure_observable on complex ket: statistical consistency over many runs."""
    np.random.seed(42)
    psi = _complex_ket_s6(seed=17, d=2)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    n_runs = 2000
    counts = {v: 0 for v in values}
    for _ in range(n_runs):
        val, _ = measure_observable(psi, op)
        counts[val] += 1
    for v, p in zip(values, probs):
        empirical = counts[v] / n_runs
        assert abs(empirical - p) < 0.1, f'empirical {empirical} vs {p}'

def test_qsc_noobs_r2_measure_povm_complex_ket_statistical_s6_28():
    """measure_povm on complex ket: statistical consistency over many runs."""
    np.random.seed(42)
    psi = _complex_ket_s6(seed=18, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    n_runs = 2000
    counts = [0, 0]
    for _ in range(n_runs):
        idx, _ = measure_povm(psi, ops)
        counts[idx] += 1
    for i, p in enumerate(probs):
        empirical = counts[i] / n_runs
        assert abs(empirical - p) < 0.1, f'empirical {empirical} vs {p}'

def test_qsc_noobs_r2_povm_tol_parameter_s6_29():
    """POVM with explicit tol parameter: small probabilities zeroed out."""
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=0.001)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[1] == 0.0
    assert states[1] is None

def test_qsc_noobs_r2_observable_tol_parameter_s6_30():
    """Observable with explicit tol parameter."""
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz(), tol=0.001)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)

def test_qsc_noobs_r2_povm_ket_normalization_s6_31():
    """Collapsed ket states are normalized."""
    psi = _complex_ket_s6(seed=19, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    for s in states:
        if s is not None:
            n = s.norm()
            assert n == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_povm_dm_trace_s6_32():
    """Collapsed density matrices have trace 1."""
    rho = _complex_rho_s6(seed=20, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    for s in states:
        if s is not None:
            tr = s.tr()
            assert np.real(tr) == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_observable_projectors_orthogonal_s6_33():
    """Projectors from observable measurement are orthogonal."""
    psi = _complex_ket_s6(seed=21, d=2)
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    if len(projectors) == 2:
        P0 = projectors[0].full()
        P1 = projectors[1].full()
        np.testing.assert_allclose(P0 @ P1, np.zeros((2, 2)), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_projectors_sum_identity_s6_34():
    """Projectors from observable measurement sum to identity (when all outcomes present)."""
    psi = _complex_ket_s6(seed=22, d=2)
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    total = sum((p.full() for p in projectors))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_identity_ops_s6_35():
    """POVM with identity-like ops: single outcome with probability 1."""
    psi = _complex_ket_s6(seed=23, d=2)
    ops = [qeye(2)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert len(probs) == 1
    assert probs[0] == pytest.approx(1.0, abs=1e-09)
    np.testing.assert_allclose(np.outer(states[0].full().flatten(), states[0].full().flatten().conj()), np.outer(psi.full().flatten(), psi.full().flatten().conj()), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measurement_statistics_observable_returns_tuple_s6_36():
    """measurement_statistics_observable returns 3-tuple."""
    psi = _complex_ket_s6(seed=24, d=2)
    res = measurement_statistics_observable(psi, sigmaz())
    assert isinstance(res, tuple)
    assert len(res) == 3

def test_qsc_noobs_r2_measurement_statistics_povm_returns_tuple_s6_37():
    """measurement_statistics_povm returns 2-tuple."""
    psi = _complex_ket_s6(seed=25, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    res = measurement_statistics_povm(psi, ops)
    assert isinstance(res, tuple)
    assert len(res) == 2

def test_qsc_noobs_r2_measure_observable_returns_tuple_s6_38():
    """measure_observable returns 2-tuple (value, state)."""
    np.random.seed(42)
    psi = _complex_ket_s6(seed=26, d=2)
    res = measure_observable(psi, sigmaz())
    assert isinstance(res, tuple)
    assert len(res) == 2

def test_qsc_noobs_r2_measure_povm_returns_tuple_s6_39():
    """measure_povm returns 2-tuple (index, state)."""
    np.random.seed(42)
    psi = _complex_ket_s6(seed=27, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    res = measure_povm(psi, ops)
    assert isinstance(res, tuple)
    assert len(res) == 2

def test_qsc_noobs_r2_povm_ket_ops_dims_mismatch_s6_40():
    """POVM with ket ops of wrong dims raises ValueError."""
    psi = basis(3, 0)
    kets = [basis(2, 0), basis(2, 1)]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, kets)

def test_qsc_noobs_r2_observable_dims_mismatch_s6_41():
    """Observable with mismatched dims raises ValueError."""
    psi = basis(3, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, sigmaz())

def test_qsc_noobs_r2_povm_dm_dims_mismatch_s6_42():
    """POVM on density matrix with mismatched dims raises ValueError."""
    rho = _complex_rho_s6(seed=28, d=3)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(rho, ops)

def test_qsc_noobs_r2_observable_dm_dims_mismatch_s6_43():
    """Observable on density matrix with mismatched dims raises ValueError."""
    rho = _complex_rho_s6(seed=29, d=3)
    with pytest.raises(ValueError):
        measurement_statistics_observable(rho, sigmaz())

def test_qsc_noobs_r2_povm_ket_ops_as_kets_dims_mismatch_s6_44():
    """POVM with ket ops of wrong dims raises ValueError."""
    psi = basis(3, 0)
    kets = [basis(2, 0), basis(2, 1)]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, kets)

def test_qsc_noobs_r2_measure_observable_complex_dm_statistical_s6_45():
    """measure_observable on complex density matrix: statistical consistency."""
    np.random.seed(42)
    rho = _complex_rho_s6(seed=30, d=2)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(rho, op)
    n_runs = 2000
    counts = {v: 0 for v in values}
    for _ in range(n_runs):
        val, _ = measure_observable(rho, op)
        counts[val] += 1
    for v, p in zip(values, probs):
        empirical = counts[v] / n_runs
        assert abs(empirical - p) < 0.1, f'empirical {empirical} vs {p}'

def test_qsc_noobs_r2_measure_povm_complex_dm_statistical_s6_46():
    """measure_povm on complex density matrix: statistical consistency."""
    np.random.seed(42)
    rho = _complex_rho_s6(seed=31, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    n_runs = 2000
    counts = [0, 0]
    for _ in range(n_runs):
        idx, _ = measure_povm(rho, ops)
        counts[idx] += 1
    for i, p in enumerate(probs):
        empirical = counts[i] / n_runs
        assert abs(empirical - p) < 0.1, f'empirical {empirical} vs {p}'

def test_qsc_noobs_r2_povm_complex_unitary_rotated_s6_47():
    """POVM with complex unitary-rotated projectors: exact probabilities."""
    psi = _complex_ket_s6(seed=32, d=2)
    U = _complex_unitary_s6(seed=33, d=2)
    M0 = U * basis(2, 0).proj() * U.dag()
    M1 = U * basis(2, 1).proj() * U.dag()
    ops = [M0, M1]
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full()
    p0 = np.real((psi_np.conj().T @ M0.full() @ psi_np)[0, 0])
    p1 = np.real((psi_np.conj().T @ M1.full() @ psi_np)[0, 0])
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_complex_unitary_rotated_s6_48():
    """Observable measurement with complex unitary-rotated observable."""
    psi = _complex_ket_s6(seed=34, d=2)
    U = _complex_unitary_s6(seed=35, d=2)
    op = U * sigmaz() * U.dag()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_val = np.real(psi.full().conj().T @ op.full() @ psi.full())[0, 0]
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_val, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_ket_ops_as_kets_complex_s6_49():
    """POVM with complex ket operators (converted to projectors)."""
    psi = _complex_ket_s6(seed=36, d=2)
    k0 = Qobj(np.array([1.0, 1j]).reshape(-1, 1) / np.sqrt(2), dims=[[2], [1]])
    k1 = Qobj(np.array([1.0, -1j]).reshape(-1, 1) / np.sqrt(2), dims=[[2], [1]])
    kets = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, kets)
    psi_np = psi.full()
    expected = [abs(psi_np[0, 0]) ** 2, abs(psi_np[1, 0]) ** 2]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_identity_dm_s6_50():
    """Observable identity on density matrix: single outcome."""
    rho = _complex_rho_s6(seed=37, d=2)
    values, projectors, probs = measurement_statistics_observable(rho, qeye(2))
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_qsc_noobs_r2_povm_identity_dm_s6_51():
    """POVM identity on density matrix: single outcome."""
    rho = _complex_rho_s6(seed=38, d=2)
    ops = [qeye(2)]
    states, probs = measurement_statistics_povm(rho, ops)
    assert len(probs) == 1
    assert probs[0] == pytest.approx(1.0, abs=1e-09)
    np.testing.assert_allclose(states[0].full(), rho.full(), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_observable_complex_ket_state_normalized_s6_52():
    """measure_observable returns normalized state."""
    np.random.seed(42)
    psi = _complex_ket_s6(seed=39, d=2)
    val, state = measure_observable(psi, sigmaz())
    assert state.norm() == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_measure_povm_complex_ket_state_normalized_s6_53():
    """measure_povm returns normalized state."""
    np.random.seed(42)
    psi = _complex_ket_s6(seed=40, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert state.norm() == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_measure_observable_complex_dm_trace_s6_54():
    """measure_observable on density matrix returns trace-1 state."""
    np.random.seed(42)
    rho = _complex_rho_s6(seed=41, d=2)
    val, state = measure_observable(rho, sigmaz())
    assert np.real(state.tr()) == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_measure_povm_complex_dm_trace_s6_55():
    """measure_povm on density matrix returns trace-1 state."""
    np.random.seed(42)
    rho = _complex_rho_s6(seed=42, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert np.real(state.tr()) == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_povm_ket_ops_as_kets_three_level_s6_56():
    """POVM with ket ops on 3-level system."""
    psi = _complex_ket_s6(seed=43, d=3)
    kets = [basis(3, 0), basis(3, 1), basis(3, 2)]
    states, probs = measurement_statistics_povm(psi, kets)
    psi_np = psi.full()
    expected = [abs(psi_np[i, 0]) ** 2 for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_three_level_dm_s6_57():
    """Observable measurement on 3-level density matrix."""
    rho = _complex_rho_s6(seed=44, d=3)
    op = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    rho_np = rho.full()
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(sorted(probs), sorted(expected), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_ket_ops_as_kets_dm_s6_58():
    """POVM with ket ops on density matrix."""
    rho = _complex_rho_s6(seed=45, d=2)
    kets = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(rho, kets)
    rho_np = rho.full()
    expected = [np.real(rho_np[0, 0]), np.real(rho_np[1, 1])]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measurement_statistics_observable_complex_dm_s6_59():
    """measurement_statistics_observable on complex density matrix."""
    rho = _complex_rho_s6(seed=46, d=2)
    values, projectors, probs = measurement_statistics_observable(rho, sigmaz())
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_z = np.real(np.trace(rho.full() @ sigmaz().full()))
    weighted = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(weighted, exp_z, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measurement_statistics_povm_complex_dm_s6_60():
    """measurement_statistics_povm on complex density matrix."""
    rho = _complex_rho_s6(seed=47, d=2)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_observable_complex_ket_deterministic_eigenstate_s6_61():
    """measure_observable on eigenstate of observable is deterministic."""
    np.random.seed(42)
    plus = (basis(2, 0) + basis(2, 1)).unit()
    val, state = measure_observable(plus, sigmax())
    assert val == pytest.approx(1.0, abs=1e-09)
    np.testing.assert_allclose(np.outer(state.full().flatten(), state.full().flatten().conj()), np.outer(plus.full().flatten(), plus.full().flatten().conj()), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_povm_complex_ket_deterministic_eigenstate_s6_62():
    """measure_povm on eigenstate of POVM element is deterministic."""
    np.random.seed(42)
    plus = (basis(2, 0) + basis(2, 1)).unit()
    plus_proj = plus.proj()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    minus_proj = minus.proj()
    ops = [plus_proj, minus_proj]
    idx, state = measure_povm(plus, ops)
    assert idx == 0
    np.testing.assert_allclose(np.outer(state.full().flatten(), state.full().flatten().conj()), np.outer(plus.full().flatten(), plus.full().flatten().conj()), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_ket_ops_as_kets_complex_phase_s6_63():
    """POVM with complex-phase kets: exact probabilities."""
    psi = _complex_ket_s6(seed=48, d=2)
    k0 = Qobj(np.array([1.0, 0.0]).reshape(-1, 1), dims=[[2], [1]])
    k1 = Qobj(np.array([0.0, np.exp(1j * np.pi / 4)]).reshape(-1, 1), dims=[[2], [1]])
    kets = [k0, k1]
    states, probs = measurement_statistics_povm(psi, kets)
    psi_np = psi.full()
    expected = [abs(psi_np[0, 0]) ** 2, abs(psi_np[1, 0]) ** 2]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_complex_ket_three_level_phase_s6_64():
    """Observable measurement on 3-level complex ket with phases."""
    psi = Qobj(np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.5 * np.sqrt(2) * np.exp(1j * np.pi / 5)]).reshape(-1, 1), dims=[[3], [1]])
    psi = psi.unit()
    op = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    psi_np = psi.full()
    expected = [abs(psi_np[i, 0]) ** 2 for i in range(3)]
    np.testing.assert_allclose(sorted(probs), sorted(expected), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_ket_ops_as_kets_three_level_phase_s6_65():
    """POVM with ket ops on 3-level complex ket with phases."""
    psi = Qobj(np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.5 * np.sqrt(2) * np.exp(1j * np.pi / 5)]).reshape(-1, 1), dims=[[3], [1]])
    psi = psi.unit()
    kets = [basis(3, 0), basis(3, 1), basis(3, 2)]
    states, probs = measurement_statistics_povm(psi, kets)
    psi_np = psi.full()
    expected = [abs(psi_np[i, 0]) ** 2 for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_observable_complex_ket_three_level_s6_66():
    """measure_observable on 3-level complex ket."""
    np.random.seed(42)
    psi = _complex_ket_s6(seed=49, d=3)
    op = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    val, state = measure_observable(psi, op)
    assert val in [1.0, 2.0, 3.0]
    assert state.norm() == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_measure_povm_complex_ket_three_level_s6_67():
    """measure_povm on 3-level complex ket."""
    np.random.seed(42)
    psi = _complex_ket_s6(seed=50, d=3)
    ops = [basis(3, 0).proj(), basis(3, 1).proj(), basis(3, 2).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx in [0, 1, 2]
    assert state.norm() == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_povm_ket_ops_as_kets_dm_three_level_s6_68():
    """POVM with ket ops on 3-level density matrix."""
    rho = _complex_rho_s6(seed=51, d=3)
    kets = [basis(3, 0), basis(3, 1), basis(3, 2)]
    states, probs = measurement_statistics_povm(rho, kets)
    rho_np = rho.full()
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_complex_ket_three_level_dm_s6_69():
    """Observable measurement on 3-level complex density matrix."""
    rho = _complex_rho_s6(seed=52, d=3)
    op = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    rho_np = rho.full()
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(sorted(probs), sorted(expected), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_measure_observable_complex_dm_three_level_s6_70():
    """measure_observable on 3-level complex density matrix."""
    np.random.seed(42)
    rho = _complex_rho_s6(seed=53, d=3)
    op = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    val, state = measure_observable(rho, op)
    assert val in [1.0, 2.0, 3.0]
    assert np.real(state.tr()) == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_measure_povm_complex_dm_three_level_s6_71():
    """measure_povm on 3-level complex density matrix."""
    np.random.seed(42)
    rho = _complex_rho_s6(seed=54, d=3)
    ops = [basis(3, 0).proj(), basis(3, 1).proj(), basis(3, 2).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx in [0, 1, 2]
    assert np.real(state.tr()) == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_povm_ket_ops_as_kets_complex_phase_dm_s6_72():
    """POVM with complex-phase kets on density matrix."""
    psi = _complex_ket_s6(seed=55, d=2)
    rho = ket2dm(psi)
    k0 = Qobj(np.array([1.0, 0.0]).reshape(-1, 1), dims=[[2], [1]])
    k1 = Qobj(np.array([0.0, np.exp(1j * np.pi / 4)]).reshape(-1, 1), dims=[[2], [1]])
    kets = [k0, k1]
    states, probs = measurement_statistics_povm(rho, kets)
    rho_np = rho.full()
    expected = [np.real(rho_np[0, 0]), np.real(rho_np[1, 1])]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_observable_complex_ket_three_level_phase_dm_s6_73():
    """Observable measurement on 3-level complex density matrix with phases."""
    psi = Qobj(np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.5 * np.sqrt(2) * np.exp(1j * np.pi / 5)]).reshape(-1, 1), dims=[[3], [1]])
    psi = psi.unit()
    rho = ket2dm(psi)
    op = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    rho_np = rho.full()
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(sorted(probs), sorted(expected), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_povm_ket_ops_as_kets_three_level_phase_dm_s6_74():
    """POVM with ket ops on 3-level complex density matrix with phases."""
    psi = Qobj(np.array([0.5, 0.5 * np.exp(1j * np.pi / 3), 0.5 * np.sqrt(2) * np.exp(1j * np.pi / 5)]).reshape(-1, 1), dims=[[3], [1]])
    psi = psi.unit()
    rho = ket2dm(psi)
    kets = [basis(3, 0), basis(3, 1), basis(3, 2)]
    states, probs = measurement_statistics_povm(rho, kets)
    rho_np = rho.full()
    expected = [np.real(rho_np[i, i]) for i in range(3)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s7(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def test_qsc_noobs_r2_povm_verify_input_type_errors_s7_1():
    """_verify_input contract: non-Qobj op/state raise TypeError or AttributeError."""
    psi = basis(2, 0)
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(psi, [np.eye(2)])
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(np.array([1, 0]), [basis(2, 0).proj()])
