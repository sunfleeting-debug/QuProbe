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
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _povm_from_unitary(U):
    """Build a rank-1 POVM from rows of a unitary: E_i = |u_i><u_i|."""
    d = U.shape[0]
    ops = []
    for i in range(d):
        row = U[i, :].reshape(d, 1)
        ops.append(Qobj(row @ row.conj().T, dims=[[d], [d]]))
    return ops

def test_qsc_r1_povm_dm_nonhermitian_op_dag_imaginary_phase_s4_1():
    """L123: op.dag() with complex phase must produce correct complex state."""
    d = 2
    rho = _complex_rho(d, seed=23)
    phase = np.exp(1j * np.pi / 3)
    op0 = np.array([[1.0, 0.3j], [0.2, phase]], dtype=complex)
    E0 = op0.conj().T @ op0
    E1 = np.eye(d) - E0
    if np.min(np.linalg.eigvalsh(E1)) < -1e-10:
        op0 = op0 * 0.5
        E0 = op0.conj().T @ op0
        E1 = np.eye(d) - E0
    w1, V1 = np.linalg.eigh(E1)
    w1 = np.clip(w1, 0, None)
    op1 = V1 @ np.diag(np.sqrt(w1)) @ V1.conj().T
    ops = [Qobj(op0, dims=[[d], [d]]), Qobj(op1, dims=[[d], [d]])]
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    for i, op in enumerate((op0, op1)):
        st = op @ rho_np @ op.conj().T
        p = np.real(np.trace(st))
        if p > 1e-12:
            np.testing.assert_allclose(probs[i], p, rtol=1e-06, atol=1e-08)
            np.testing.assert_allclose(states[i].full(), st / p, rtol=1e-06, atol=1e-08)
            assert np.max(np.abs(np.imag(states[i].full()))) > 1e-06

def test_qsc_r1_povm_ket_nonhermitian_op_dag_complex_phase_s4_2():
    """L179: op.dag() with complex phase on ket state."""
    d = 2
    psi = _complex_ket(d, seed=53)
    phase = np.exp(1j * np.pi / 3)
    op0 = np.array([[1.0, 0.2j], [0.3, phase]], dtype=complex)
    E0 = op0.conj().T @ op0
    if np.max(np.linalg.eigvalsh(E0)) > 0.9:
        op0 = op0 * 0.5
        E0 = op0.conj().T @ op0
    E1 = np.eye(d) - E0
    w1, V1 = np.linalg.eigh(E1)
    w1 = np.clip(w1, 0, None)
    op1 = V1 @ np.diag(np.sqrt(w1)) @ V1.conj().T
    ops = [Qobj(op0, dims=[[d], [d]]), Qobj(op1, dims=[[d], [d]])]
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    for i, op in enumerate((op0, op1)):
        v = op @ psi_np
        p = np.real(np.vdot(v, v))
        if p > 1e-12:
            np.testing.assert_allclose(probs[i], p, rtol=1e-06, atol=1e-08)
            got = states[i].full().ravel()
            exp = v / np.sqrt(p)
            np.testing.assert_allclose(np.outer(got, got.conj()), np.outer(exp, exp.conj()), rtol=1e-06, atol=1e-08)

def test_qsc_r1_povm_ket_operator_list_s4_3():
    """POVM given as list of kets (rank-1 projectors)."""
    d = 2
    psi = _complex_ket(d, seed=61)
    U = _complex_unitary(d, seed=67)
    ops = [Qobj(U[i, :].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    ref_probs = []
    for i in range(d):
        row = U[i, :]
        p = np.abs(np.vdot(row, psi_np)) ** 2
        ref_probs.append(p)
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-08)

def test_qsc_r1_povm_dm_operator_list_s4_4():
    """POVM on density matrix with rank-1 projectors."""
    d = 2
    rho = _complex_rho(d, seed=71)
    U = _complex_unitary(d, seed=73)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    ref_probs = []
    for i in range(d):
        row = U[i, :].reshape(d, 1)
        E = row @ row.conj().T
        p = np.real(np.trace(E @ rho_np))
        ref_probs.append(p)
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-08)

def test_qsc_r1_povm_not_sum_to_identity_raises_s4_5():
    """POVM ops not summing to identity must raise ValueError."""
    d = 2
    psi = _complex_ket(d, seed=79)
    ops = [Qobj(np.eye(d) * 0.3, dims=[[d], [d]]), Qobj(np.eye(d) * 0.3, dims=[[d], [d]])]
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(psi, ops)

def test_qsc_r1_povm_zero_probability_returns_none_s4_6():
    """POVM outcome with zero probability yields None state and 0 probability."""
    d = 2
    psi = basis(2, 0)
    ops = [Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]]), Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [1.0, 0.0], atol=1e-08)
    assert states[0] is not None
    assert states[1] is None

def test_qsc_r1_observable_statistics_complex_state_s4_7():
    """measurement_statistics_observable on complex ket with non-trivial phases."""
    d = 2
    psi = _complex_ket(d, seed=83)
    U = _complex_unitary(d, seed=89)
    H = U @ np.diag([-1.0, 1.0]) @ U.conj().T
    H = 0.5 * (H + H.conj().T)
    op = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    psi_np = psi.full().ravel()
    evals, evecs = np.linalg.eigh(H)
    ref_probs = []
    for k in range(d):
        v = evecs[:, k]
        ref_probs.append(np.abs(np.vdot(v, psi_np)) ** 2)
    order = np.argsort(evals)
    evals = evals[order]
    ref_probs = [ref_probs[i] for i in order]
    np.testing.assert_allclose(sorted(probs), sorted(ref_probs), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-08)
    for v in values:
        assert np.min(np.abs(evals - v)) < 1e-06

def test_qsc_r1_observable_statistics_dm_s4_8():
    """measurement_statistics_observable on complex density matrix."""
    d = 2
    rho = _complex_rho(d, seed=97)
    U = _complex_unitary(d, seed=101)
    H = U @ np.diag([-1.0, 1.0]) @ U.conj().T
    H = 0.5 * (H + H.conj().T)
    op = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    rho_np = rho.full()
    evals, evecs = np.linalg.eigh(H)
    ref_probs = []
    for k in range(d):
        v = evecs[:, k].reshape(d, 1)
        P = v @ v.conj().T
        ref_probs.append(np.real(np.trace(P @ rho_np)))
    np.testing.assert_allclose(sorted(probs), sorted(ref_probs), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-08)

def test_qsc_r1_observable_degenerate_eigenvalues_s4_9():
    """Degenerate eigenvalues grouped into single projector."""
    d = 2
    psi = _complex_ket(d, seed=103)
    op = Qobj(np.eye(d), dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, atol=1e-08)
    np.testing.assert_allclose(probs[0], 1.0, atol=1e-08)
    np.testing.assert_allclose(projectors[0].full(), np.eye(d), atol=1e-08)

def test_qsc_r1_measure_observable_returns_valid_outcome_s4_10():
    """measure_observable returns eigenvalue and collapsed state."""
    np.random.seed(42)
    d = 2
    psi = _complex_ket(d, seed=107)
    U = _complex_unitary(d, seed=109)
    H = U @ np.diag([-1.0, 1.0]) @ U.conj().T
    H = 0.5 * (H + H.conj().T)
    op = Qobj(H, dims=[[d], [d]])
    val, state = measure_observable(psi, op)
    evals = np.linalg.eigvalsh(H)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.norm(), 1.0, atol=1e-08)
    residual = op.full() @ state.full().ravel() - val * state.full().ravel()
    assert np.linalg.norm(residual) < 1e-06

def test_qsc_r1_measure_observable_dm_s4_11():
    """measure_observable on density matrix."""
    np.random.seed(42)
    d = 2
    rho = _complex_rho(d, seed=113)
    U = _complex_unitary(d, seed=127)
    H = U @ np.diag([-1.0, 1.0]) @ U.conj().T
    H = 0.5 * (H + H.conj().T)
    op = Qobj(H, dims=[[d], [d]])
    val, state = measure_observable(rho, op)
    evals = np.linalg.eigvalsh(H)
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(state.tr(), 1.0, atol=1e-08)
    rho_out = state.full()
    np.testing.assert_allclose(rho_out @ rho_out, rho_out, atol=1e-06)

def test_qsc_r1_measure_povm_returns_valid_outcome_s4_12():
    """measure_povm returns index and collapsed state."""
    np.random.seed(42)
    d = 2
    psi = _complex_ket(d, seed=131)
    U = _complex_unitary(d, seed=137)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, atol=1e-08)

def test_qsc_r1_measure_povm_dm_s4_13():
    """measure_povm on density matrix."""
    np.random.seed(42)
    d = 2
    rho = _complex_rho(d, seed=139)
    U = _complex_unitary(d, seed=149)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(rho, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.tr(), 1.0, atol=1e-08)

def test_qsc_r1_dispatch_measurement_statistics_s4_14():
    """measurement_statistics dispatches to observable vs povm."""
    d = 2
    psi = _complex_ket(d, seed=151)
    op = Qobj(sigmaz().full(), dims=[[2], [2]])
    res_obs = measurement_statistics(psi, op)
    assert len(res_obs) == 3
    U = _complex_unitary(d, seed=157)
    ops = _povm_from_unitary(U)
    res_povm = measurement_statistics(psi, ops)
    assert len(res_povm) == 2

def test_qsc_r1_dispatch_measure_s4_15():
    """measure dispatches to measure_observable vs measure_povm."""
    np.random.seed(42)
    d = 2
    psi = _complex_ket(d, seed=163)
    op = Qobj(sigmaz().full(), dims=[[2], [2]])
    val, state = measure(psi, op)
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(state.norm(), 1.0, atol=1e-08)
    U = _complex_unitary(d, seed=167)
    ops = _povm_from_unitary(U)
    idx, state2 = measure(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state2.norm(), 1.0, atol=1e-08)

def test_qsc_r1_povm_ket_three_outcome_s4_16():
    """Three-outcome POVM on complex ket."""
    d = 3
    psi = _complex_ket(d, seed=181)
    U = _complex_unitary(d, seed=191)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    ref_probs = []
    for i in range(d):
        row = U[i, :]
        ref_probs.append(np.abs(np.vdot(row, psi_np)) ** 2)
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-08)

def test_qsc_r1_povm_dm_three_outcome_s4_17():
    """Three-outcome POVM on complex density matrix."""
    d = 3
    rho = _complex_rho(d, seed=193)
    U = _complex_unitary(d, seed=197)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    ref_probs = []
    for i in range(d):
        row = U[i, :].reshape(d, 1)
        E = row @ row.conj().T
        ref_probs.append(np.real(np.trace(E @ rho_np)))
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-08)

def test_qsc_r1_observable_three_level_s4_18():
    """Observable measurement on 3-level complex state."""
    d = 3
    psi = _complex_ket(d, seed=199)
    U = _complex_unitary(d, seed=211)
    H = U @ np.diag([-1.0, 0.0, 1.0]) @ U.conj().T
    H = 0.5 * (H + H.conj().T)
    op = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    psi_np = psi.full().ravel()
    evals, evecs = np.linalg.eigh(H)
    ref_probs = []
    for k in range(d):
        v = evecs[:, k]
        ref_probs.append(np.abs(np.vdot(v, psi_np)) ** 2)
    np.testing.assert_allclose(sorted(probs), sorted(ref_probs), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-08)

def test_qsc_r1_povm_ket_operator_list_three_level_s4_19():
    """POVM given as list of kets on 3-level state."""
    d = 3
    psi = _complex_ket(d, seed=223)
    U = _complex_unitary(d, seed=227)
    ops = [Qobj(U[i, :].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    ref_probs = []
    for i in range(d):
        row = U[i, :]
        ref_probs.append(np.abs(np.vdot(row, psi_np)) ** 2)
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s5(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s5(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s5(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _povm_from_unitary_s5(U):
    """Build a rank-1 POVM from rows of a unitary: E_i = |u_i><u_i|."""
    d = U.shape[0]
    ops = []
    for i in range(d):
        row = U[i, :].reshape(d, 1)
        ops.append(Qobj(row @ row.conj().T, dims=[[d], [d]]))
    return ops

def test_qsc_r1_verify_input_errors_s5_1():
    """_verify_input error contracts via public API."""
    d = 2
    psi = _complex_ket_s5(d, seed=173)
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(psi, [np.eye(d)])
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(np.array([1, 0]), [Qobj(np.eye(d), dims=[[d], [d]])])
    psi3 = _complex_ket_s5(3, seed=179)
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi3, [Qobj(np.eye(d), dims=[[d], [d]])])

def test_qsc_r1_povm_dm_nonhermitian_density_raises_s5_2():
    """Non-Hermitian density matrix in POVM raises TypeError."""
    d = 2
    rho_nh = np.array([[0.5, 0.1], [0.0, 0.5]], dtype=complex)
    rho_q = Qobj(rho_nh, dims=[[d], [d]])
    ops = [Qobj(np.eye(d) * 0.5, dims=[[d], [d]]), Qobj(np.eye(d) * 0.5, dims=[[d], [d]])]
    with pytest.raises((TypeError, ValueError)):
        measurement_statistics_povm(rho_q, ops)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _rand_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_unitary(d, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _phase_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi, dims=[[2], [1]])

def test_qsc_r2_verify_input_type_and_dims_contracts_s6_1():
    ket = basis(2, 0)
    op = sigmaz()
    with pytest.raises(TypeError):
        measurement_statistics_observable(ket, np.eye(2))
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.array([1.0, 0.0]), op)
    with pytest.raises(ValueError):
        measurement_statistics_observable(ket, ket)
    ket3 = basis(3, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(ket3, op)
    dm3 = _rand_dm(3, seed=11)
    with pytest.raises(ValueError):
        measurement_statistics_observable(dm3, op)
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(ValueError):
        measurement_statistics_observable(sup, op)

def test_qsc_r2_povm_statistics_ket_complex_phase_s6_2():
    psi = _phase_ket()
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    ops = [plus.proj(), minus.proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    p_ref = [abs(expect(op, psi)) for op in ops]
    np.testing.assert_allclose(probs, p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st, op, p in zip(states, ops, probs):
        if p > 1e-12:
            np.testing.assert_allclose(st.norm(), 1.0, rtol=1e-06, atol=1e-07)
            expected = (op * psi).full().ravel()
            expected = expected / np.linalg.norm(expected)
            np.testing.assert_allclose(np.outer(st.full().ravel(), st.full().ravel().conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_statistics_dm_complex_s6_3():
    rho = _rand_dm(2, seed=42)
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    ops = [plus.proj(), minus.proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    p_ref = [np.real(np.trace(op.full() @ rho.full())) for op in ops]
    np.testing.assert_allclose(probs, p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st, op, p in zip(states, ops, probs):
        if p > 1e-12:
            expected = op.full() @ rho.full() @ op.full().conj().T / p
            np.testing.assert_allclose(st.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_ket_operators_auto_projector_s6_4():
    psi = _phase_ket()
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    p_ref = [abs(psi.full().ravel()[0]) ** 2, abs(psi.full().ravel()[1]) ** 2]
    np.testing.assert_allclose(probs, p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_not_identity_raises_s6_5():
    psi = _phase_ket()
    ops = [basis(2, 0).proj(), 0.5 * basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_r2_povm_zero_probability_returns_none_s6_6():
    psi = basis(2, 0)
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    ops = [plus.proj(), minus.proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    ops2 = [basis(2, 0).proj(), basis(2, 1).proj()]
    states2, probs2 = measurement_statistics_povm(psi, ops2)
    assert states2[1] is None
    assert probs2[1] == 0.0
    np.testing.assert_allclose(probs2[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_statistics_degenerate_grouping_s6_7():
    psi = _phase_ket()
    op = qeye(2)
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_statistics_dm_complex_s6_8():
    rho = _rand_dm(2, seed=42)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(rho, op)
    p_ref = [np.real(np.trace(pr.full() @ rho.full())) for pr in projectors]
    np.testing.assert_allclose(probs, p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_statistics_3level_complex_s6_9():
    rng = np.random.default_rng(3)
    psi = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi, dims=[[3], [1]])
    op = Qobj(np.diag([-1.0, 0.0, 2.0]), dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(ket, op)
    p_ref = [abs(psi[i]) ** 2 for i in range(3)]
    evals, _ = op.eigenstates()
    order = np.argsort(evals)
    expected_probs = [p_ref[i] for i in order]
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_ket_and_dm_s6_10():
    np.random.seed(42)
    psi = _phase_ket()
    op = sigmaz()
    val, st = measure_observable(psi, op)
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(st.norm(), 1.0, rtol=1e-06, atol=1e-07)
    residual = op.full() @ st.full().ravel() - val * st.full().ravel()
    np.testing.assert_allclose(residual, 0.0, atol=1e-06)
    rho = _rand_dm(2, seed=42)
    val2, st2 = measure_observable(rho, op)
    assert val2 in (-1.0, 1.0)
    np.testing.assert_allclose(st2.tr(), 1.0, rtol=1e-06, atol=1e-07)
    residual2 = op.full() @ st2.full() - val2 * st2.full()
    np.testing.assert_allclose(residual2, 0.0, atol=1e-06)

def test_qsc_r2_measure_povm_ket_and_dm_s6_11():
    np.random.seed(42)
    psi = _phase_ket()
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    ops = [plus.proj(), minus.proj()]
    idx, st = measure_povm(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(st.norm(), 1.0, rtol=1e-06, atol=1e-07)
    rho = _rand_dm(2, seed=42)
    idx2, st2 = measure_povm(rho, ops)
    assert idx2 in (0, 1)
    np.testing.assert_allclose(st2.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_measurement_statistics_and_measure_s6_12():
    np.random.seed(42)
    psi = _phase_ket()
    op = sigmaz()
    values, projectors, probs = measurement_statistics(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    val, st = measure(psi, op)
    assert val in (-1.0, 1.0)
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    ops = [plus.proj(), minus.proj()]
    states, probs2 = measurement_statistics(psi, ops)
    np.testing.assert_allclose(sum(probs2), 1.0, rtol=1e-06, atol=1e-07)
    idx, st2 = measure(psi, ops)
    assert idx in (0, 1)

def test_qsc_r2_povm_statistics_unitary_covariance_s6_13():
    psi = _phase_ket()
    U = Qobj(_rand_unitary(2, seed=7), dims=[[2], [2]])
    psi_rot = U * psi
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    ops = [plus.proj(), minus.proj()]
    ops_rot = [U * op * U.dag() for op in ops]
    _, probs = measurement_statistics_povm(psi, ops)
    _, probs_rot = measurement_statistics_povm(psi_rot, ops_rot)
    np.testing.assert_allclose(probs, probs_rot, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_statistics_unitary_covariance_s6_14():
    psi = _phase_ket()
    U = Qobj(_rand_unitary(2, seed=7), dims=[[2], [2]])
    psi_rot = U * psi
    op = sigmaz()
    op_rot = U * op * U.dag()
    values, _, probs = measurement_statistics_observable(psi, op)
    values_rot, _, probs_rot = measurement_statistics_observable(psi_rot, op_rot)
    np.testing.assert_allclose(probs, probs_rot, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, values_rot, rtol=1e-06, atol=1e-07)

def test_qsc_r2_two_qubit_asymmetric_observable_s6_15():
    psi = (tensor(basis(2, 0), basis(2, 0)) + np.exp(1j * np.pi / 3) * tensor(basis(2, 1), basis(2, 1))).unit()
    op = tensor(sigmaz(), sigmax())
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    exp_val = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(exp_val, expect(op, psi), rtol=1e-06, atol=1e-07)

def test_qsc_r2_noncommuting_povm_consistency_s6_16():
    psi = _phase_ket()
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    ops = [plus.proj(), minus.proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    values, _, probs_obs = measurement_statistics_observable(psi, sigmax())
    np.testing.assert_allclose(sorted(probs), sorted(probs_obs), rtol=1e-06, atol=1e-07)

def test_qsc_r2_ket_vs_dm_povm_consistency_s6_17():
    psi = _phase_ket()
    rho = ket2dm(psi)
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    ops = [plus.proj(), minus.proj()]
    states_k, probs_k = measurement_statistics_povm(psi, ops)
    states_d, probs_d = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(probs_k, probs_d, rtol=1e-06, atol=1e-07)
    for sk, sd in zip(states_k, states_d):
        if sk is not None and sd is not None:
            np.testing.assert_allclose(ket2dm(sk).full(), sd.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_ket_vs_dm_observable_consistency_s6_18():
    psi = _phase_ket()
    rho = ket2dm(psi)
    op = sigmaz()
    v_k, _, p_k = measurement_statistics_observable(psi, op)
    v_d, _, p_d = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(v_k, v_d, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(p_k, p_d, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_tol_parameter_s6_19():
    eps = 1e-10
    psi = Qobj(np.array([np.sqrt(1 - eps ** 2), eps], dtype=complex), dims=[[2], [1]])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-06)
    assert states[1] is None
    assert probs[1] == 0.0
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
