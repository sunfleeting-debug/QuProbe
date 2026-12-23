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
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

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
    return U

def _povm_from_unitary(U):
    """Build a rank-1 projective POVM from columns of a unitary."""
    d = U.shape[0]
    return [Qobj(np.outer(U[:, i], U[:, i].conj()), dims=[[d], [d]]) for i in range(d)]

def _complex_hermitian(seed=42, d=3):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def test_qsc_noobs_r1_povm_statistics_ket_complex_unitary_s4_1():
    d = 3
    psi = _complex_ket(seed=7, d=d)
    U = _complex_unitary(seed=11, d=d)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    expected_probs = [abs(np.vdot(U[:, i], psi_np)) ** 2 for i in range(d)]
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for i, st in enumerate(states):
        if expected_probs[i] > 1e-12:
            ref = U[:, i] * np.vdot(U[:, i], psi_np)
            ref = ref / np.linalg.norm(ref)
            v = st.full().ravel()
            np.testing.assert_allclose(np.outer(v, v.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)
        else:
            assert st is None

def test_qsc_noobs_r1_povm_statistics_dm_complex_s4_2():
    d = 3
    rho = _complex_rho(seed=13, d=d)
    U = _complex_unitary(seed=17, d=d)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    expected_probs = [np.real(np.vdot(U[:, i], rho_np @ U[:, i])) for i in range(d)]
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for i, st in enumerate(states):
        if expected_probs[i] > 1e-12:
            ref = np.outer(U[:, i], U[:, i].conj()) @ rho_np
            ref = ref @ np.outer(U[:, i], U[:, i].conj())
            ref = ref / expected_probs[i]
            np.testing.assert_allclose(st.full(), ref, rtol=1e-06, atol=1e-07)
        else:
            assert st is None

def test_qsc_noobs_r1_povm_ket_operators_rank1_s4_3():
    """POVM given as kets (rank-1 operators) should be converted via op*op.dag()."""
    d = 2
    psi = _complex_ket(seed=21, d=d)
    U = _complex_unitary(seed=23, d=d)
    ket_ops = [Qobj(U[:, i].reshape(d, 1), dims=[[d], [1]]) for i in range(d)]
    states, probs = measurement_statistics_povm(psi, ket_ops)
    psi_np = psi.full().ravel()
    expected = [abs(np.vdot(U[:, i], psi_np)) ** 2 for i in range(d)]
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_zero_probability_returns_none_s4_4():
    """A POVM element orthogonal to the state must yield None and prob 0."""
    psi = basis(2, 0)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[1] is None
    np.testing.assert_allclose(states[0].full(), basis(2, 0).full(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_not_summing_to_identity_raises_s4_5():
    psi = _complex_ket(seed=31, d=2)
    ops = [ket2dm(basis(2, 0)), 0.5 * ket2dm(basis(2, 1))]
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r1_povm_non_hermitian_dm_raises_s4_6():
    """Non-Hermitian 'density matrix' should raise TypeError."""
    rng = np.random.default_rng(5)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    bad = Qobj(A, dims=[[2], [2]])
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    with pytest.raises(TypeError):
        measurement_statistics_povm(bad, ops)

def test_qsc_noobs_r1_observable_statistics_ket_complex_s4_7():
    d = 3
    psi = _complex_ket(seed=41, d=d)
    H = _complex_hermitian(seed=43, d=d)
    values, projectors, probs = measurement_statistics_observable(psi, H)
    evals, evecs = np.linalg.eigh(H.full())
    psi_np = psi.full().ravel()
    assert len(values) == d
    np.testing.assert_allclose(sorted(values), sorted(evals), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for val, proj, p in zip(values, projectors, probs):
        idx = int(np.argmin(np.abs(evals - val)))
        v = evecs[:, idx]
        np.testing.assert_allclose(proj.full(), np.outer(v, v.conj()), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(p, abs(np.vdot(v, psi_np)) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_observable_statistics_dm_complex_s4_8():
    d = 3
    rho = _complex_rho(seed=47, d=d)
    H = _complex_hermitian(seed=53, d=d)
    values, projectors, probs = measurement_statistics_observable(rho, H)
    evals, evecs = np.linalg.eigh(H.full())
    rho_np = rho.full()
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for val, proj, p in zip(values, projectors, probs):
        idx = int(np.argmin(np.abs(evals - val)))
        v = evecs[:, idx]
        P = np.outer(v, v.conj())
        np.testing.assert_allclose(proj.full(), P, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(p, np.real(np.trace(P @ rho_np)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_observable_degenerate_subspace_s4_9():
    """Degenerate eigenvalues must be grouped into a single projector."""
    d = 3
    U = _complex_unitary(seed=59, d=d)
    diag = np.diag([1.0, 1.0, 2.0])
    H = Qobj(U @ diag @ U.conj().T, dims=[[d], [d]])
    psi = _complex_ket(seed=61, d=d)
    values, projectors, probs = measurement_statistics_observable(psi, H)
    assert len(values) == 2
    np.testing.assert_allclose(sorted(values), [1.0, 2.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for val, proj in zip(values, projectors):
        if np.isclose(val, 1.0):
            np.testing.assert_allclose(np.trace(proj.full()), 2.0, rtol=1e-06, atol=1e-07)
        else:
            np.testing.assert_allclose(np.trace(proj.full()), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_observable_ket_s4_10():
    np.random.seed(0)
    d = 3
    psi = _complex_ket(seed=67, d=d)
    H = _complex_hermitian(seed=71, d=d)
    val, state = measure_observable(psi, H)
    evals = np.linalg.eigvalsh(H.full())
    assert np.min(np.abs(evals - val)) < 1e-06
    residual = H.full() @ state.full().ravel() - val * state.full().ravel()
    assert np.linalg.norm(residual) < 1e-06
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_observable_dm_s4_11():
    np.random.seed(1)
    d = 3
    rho = _complex_rho(seed=73, d=d)
    H = _complex_hermitian(seed=79, d=d)
    val, state = measure_observable(rho, H)
    evals = np.linalg.eigvalsh(H.full())
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(np.trace(state.full()), 1.0, rtol=1e-06, atol=1e-07)
    comm = H.full() @ state.full() - state.full() @ H.full()
    assert np.linalg.norm(comm) < 1e-06

def test_qsc_noobs_r1_measure_povm_ket_s4_12():
    np.random.seed(2)
    d = 3
    psi = _complex_ket(seed=83, d=d)
    U = _complex_unitary(seed=89, d=d)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(psi, ops)
    assert 0 <= idx < d
    v = state.full().ravel()
    ref = U[:, idx]
    np.testing.assert_allclose(np.outer(v, v.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_povm_dm_s4_13():
    np.random.seed(3)
    d = 3
    rho = _complex_rho(seed=97, d=d)
    U = _complex_unitary(seed=101, d=d)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(rho, ops)
    assert 0 <= idx < d
    P = np.outer(U[:, idx], U[:, idx].conj())
    np.testing.assert_allclose(state.full(), P, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_dispatch_measurement_statistics_s4_14():
    d = 3
    psi = _complex_ket(seed=103, d=d)
    H = _complex_hermitian(seed=107, d=d)
    U = _complex_unitary(seed=109, d=d)
    ops = _povm_from_unitary(U)
    v1, p1, pr1 = measurement_statistics(psi, H)
    v2, p2, pr2 = measurement_statistics_observable(psi, H)
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-06, atol=1e-07)
    s1, pr3 = measurement_statistics(psi, ops)
    s2, pr4 = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(pr3, pr4, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_dispatch_measure_s4_15():
    np.random.seed(4)
    d = 3
    psi = _complex_ket(seed=113, d=d)
    H = _complex_hermitian(seed=127, d=d)
    U = _complex_unitary(seed=131, d=d)
    ops = _povm_from_unitary(U)
    val, st = measure(psi, H)
    evals = np.linalg.eigvalsh(H.full())
    assert np.min(np.abs(evals - val)) < 1e-06
    idx, st2 = measure(psi, ops)
    assert 0 <= idx < d

def test_qsc_noobs_r1_verify_input_type_errors_s4_16():
    psi = _complex_ket(seed=137, d=2)
    H = _complex_hermitian(seed=139, d=2)
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, 'not a qobj')
    with pytest.raises(TypeError):
        measurement_statistics_observable('not a qobj', H)

def test_qsc_noobs_r1_verify_input_dim_mismatch_s4_17():
    psi2 = _complex_ket(seed=149, d=2)
    H3 = _complex_hermitian(seed=151, d=3)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi2, H3)

def test_qsc_noobs_r1_verify_input_state_must_be_ket_or_dm_s4_18():
    H = _complex_hermitian(seed=157, d=2)
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(ValueError):
        measurement_statistics_observable(sup, H)

def test_qsc_noobs_r1_observable_statistics_unitary_covariance_s4_19():
    """measurement_statistics_observable(V rho V†, V H V†) == same values/probs."""
    d = 3
    rho = _complex_rho(seed=163, d=d)
    H = _complex_hermitian(seed=167, d=d)
    V = _complex_unitary(seed=173, d=d)
    rho2 = Qobj(V @ rho.full() @ V.conj().T, dims=[[d], [d]])
    H2 = Qobj(V @ H.full() @ V.conj().T, dims=[[d], [d]])
    v1, p1, pr1 = measurement_statistics_observable(rho, H)
    v2, p2, pr2 = measurement_statistics_observable(rho2, H2)
    np.testing.assert_allclose(sorted(v1), sorted(v2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(pr1), sorted(pr2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_statistics_unitary_covariance_s4_20():
    """POVM statistics invariant under simultaneous unitary conjugation."""
    d = 3
    psi = _complex_ket(seed=179, d=d)
    U = _complex_unitary(seed=181, d=d)
    V = _complex_unitary(seed=191, d=d)
    ops = _povm_from_unitary(U)
    psi2 = Qobj(V @ psi.full(), dims=[[d], [1]])
    ops2 = [Qobj(V @ op.full() @ V.conj().T, dims=[[d], [d]]) for op in ops]
    _, pr1 = measurement_statistics_povm(psi, ops)
    _, pr2 = measurement_statistics_povm(psi2, ops2)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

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
    return U

def _povm_from_unitary_s5(U):
    """Build a rank-1 projective POVM from columns of a unitary."""
    d = U.shape[0]
    return [Qobj(np.outer(U[:, i], U[:, i].conj()), dims=[[d], [d]]) for i in range(d)]

def _complex_hermitian_s5(seed=42, d=3):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def test_qsc_noobs_r1_observable_pauli_y_odd_s5_1():
    """Odd-Y Pauli observable on a complex state: check imaginary phase sensitivity."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    expected_ey = 2 * 0.6 * 0.8 * np.sin(np.pi / 3)
    got_ey = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(got_ey, expected_ey, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_two_qubit_entangled_observable_s5_2():
    """Entangled 2-qubit state with complex phase; check ZZ and XX statistics."""
    psi = Qobj(np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    ZZ = tensor(sigmaz(), sigmaz())
    values, projectors, probs = measurement_statistics_observable(psi, ZZ)
    np.testing.assert_allclose(sorted(values), [1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    got = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-07)
    XX = tensor(sigmax(), sigmax())
    values2, _, probs2 = measurement_statistics_observable(psi, XX)
    got2 = sum((v * p for v, p in zip(values2, probs2)))
    np.testing.assert_allclose(got2, 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_two_qubit_povm_bell_basis_s5_3():
    """Bell-basis POVM on a complex entangled state."""
    psi = Qobj(np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    bell = [np.array([1, 0, 0, 1]) / np.sqrt(2), np.array([1, 0, 0, -1]) / np.sqrt(2), np.array([0, 1, 1, 0]) / np.sqrt(2), np.array([0, 1, -1, 0]) / np.sqrt(2)]
    ops = [Qobj(np.outer(b, b.conj()), dims=[[2, 2], [2, 2]]) for b in bell]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 0.75, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], 0.25, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[2:], [0.0, 0.0], atol=1e-07)
    assert states[2] is None and states[3] is None

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _phase_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi.reshape(-1, 1), dims=[[2], [1]])

def _phase_dm():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])

def _povm_from_unitary_s6(U):
    return [Qobj(np.outer(U[:, i], U[:, i].conj()), dims=[[2], [2]]) for i in range(U.shape[1])]

def test_qsc_noobs_r2_povm_ket_complex_phase_exact_s6_1():
    psi = _phase_ket()
    U = _rand_unitary(2, seed=7)
    ops = _povm_from_unitary_s6(U)
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    expected_probs = [abs(np.vdot(U[:, i], psi_np)) ** 2 for i in range(2)]
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for i, st in enumerate(states):
        if expected_probs[i] > 1e-12:
            v = st.full().ravel()
            ref = U[:, i] * np.vdot(U[:, i], psi_np) / np.sqrt(expected_probs[i])
            np.testing.assert_allclose(np.outer(v, v.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)
        else:
            assert st is None

def test_qsc_noobs_r2_povm_dm_complex_mixed_exact_s6_2():
    rho_np = _rand_dm(2, seed=11)
    rho = Qobj(rho_np, dims=[[2], [2]])
    U = _rand_unitary(2, seed=13)
    ops = _povm_from_unitary_s6(U)
    states, probs = measurement_statistics_povm(rho, ops)
    expected_probs = [np.real(np.vdot(U[:, i], rho_np @ U[:, i])) for i in range(2)]
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for i, st in enumerate(states):
        if expected_probs[i] > 1e-12:
            P = np.outer(U[:, i], U[:, i].conj())
            ref = P @ rho_np @ P / expected_probs[i]
            np.testing.assert_allclose(st.full(), ref, rtol=1e-06, atol=1e-07)
        else:
            assert st is None

def test_qsc_noobs_r2_povm_ket_operators_are_kets_s6_3():
    psi = _phase_ket()
    U = _rand_unitary(2, seed=17)
    kets = [Qobj(U[:, i].reshape(-1, 1), dims=[[2], [1]]) for i in range(2)]
    states, probs = measurement_statistics_povm(psi, kets)
    psi_np = psi.full().ravel()
    expected = [abs(np.vdot(U[:, i], psi_np)) ** 2 for i in range(2)]
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_zero_probability_returns_none_s6_4():
    psi = basis(2, 0)
    ops = [Qobj(np.outer([1, 0], [1, 0]), dims=[[2], [2]]), Qobj(np.outer([0, 1], [0, 1]), dims=[[2], [2]])]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[1] is None
    np.testing.assert_allclose(states[0].full().ravel(), [1, 0], atol=1e-07)

def test_qsc_noobs_r2_povm_not_sum_to_identity_raises_s6_5():
    psi = _phase_ket()
    ops = [Qobj(np.outer([1, 0], [1, 0]), dims=[[2], [2]]), Qobj(np.outer([0, 1], [0, 1]), dims=[[2], [2]]) * 0.5]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_povm_non_hermitian_dm_raises_s6_6():
    bad = Qobj(np.array([[1.0, 0.0], [0.0, 1j]]), dims=[[2], [2]])
    ops = [Qobj(np.outer([1, 0], [1, 0]), dims=[[2], [2]]), Qobj(np.outer([0, 1], [0, 1]), dims=[[2], [2]])]
    with pytest.raises(TypeError):
        measurement_statistics_povm(bad, ops)

def test_qsc_noobs_r2_observable_ket_complex_phase_exact_s6_7():
    psi = _phase_ket()
    op = sigmax()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    psi_np = psi.full().ravel()
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for val, P, p in zip(values, projectors, probs):
        P_np = P.full()
        np.testing.assert_allclose(P_np @ P_np, P_np, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(P_np), 1.0, rtol=1e-06, atol=1e-07)
        exp_val = np.real(np.vdot(psi_np, P_np @ psi_np))
        np.testing.assert_allclose(p, exp_val, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_dm_complex_mixed_exact_s6_8():
    rho_np = _rand_dm(2, seed=23)
    rho = Qobj(rho_np, dims=[[2], [2]])
    op = sigmay()
    values, projectors, probs = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for P, p in zip(projectors, probs):
        P_np = P.full()
        exp_val = np.real(np.trace(P_np @ rho_np))
        np.testing.assert_allclose(p, exp_val, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_degenerate_spectrum_projector_s6_9():
    op = Qobj(np.diag([1.0, 1.0, -1.0]), dims=[[3], [3]])
    psi = Qobj(np.array([1, 1, 0], dtype=complex).reshape(-1, 1) / np.sqrt(2), dims=[[3], [1]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    P_np = projectors[0].full()
    np.testing.assert_allclose(P_np, np.diag([1.0, 1.0, 0.0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_zero_probability_omitted_s6_10():
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_non_hermitian_dm_raises_s6_11():
    bad = Qobj(np.array([[1.0, 0.0], [0.0, 1j]]), dims=[[2], [2]])
    with pytest.raises(TypeError):
        measurement_statistics_observable(bad, sigmaz())

def test_qsc_noobs_r2_measure_observable_ket_collapse_s6_12():
    np.random.seed(42)
    psi = _phase_ket()
    op = sigmax()
    val, state = measure_observable(psi, op)
    assert val in (-1.0, 1.0)
    v = state.full().ravel()
    np.testing.assert_allclose(sigmaz().full() @ v, v, atol=1e-07) if False else None
    np.testing.assert_allclose(op.full() @ v, val * v, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(v), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_observable_dm_collapse_s6_13():
    np.random.seed(42)
    rho_np = _rand_dm(2, seed=29)
    rho = Qobj(rho_np, dims=[[2], [2]])
    op = sigmay()
    val, state = measure_observable(rho, op)
    assert val in (-1.0, 1.0)
    st_np = state.full()
    np.testing.assert_allclose(st_np @ st_np, st_np, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(st_np), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(op.full() @ st_np, val * st_np, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_povm_ket_collapse_s6_14():
    np.random.seed(42)
    psi = _phase_ket()
    U = _rand_unitary(2, seed=31)
    ops = _povm_from_unitary_s6(U)
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    v = state.full().ravel()
    np.testing.assert_allclose(np.linalg.norm(v), 1.0, rtol=1e-06, atol=1e-07)
    overlap = abs(np.vdot(U[:, idx], v))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_povm_dm_collapse_s6_15():
    np.random.seed(42)
    rho_np = _rand_dm(2, seed=37)
    rho = Qobj(rho_np, dims=[[2], [2]])
    U = _rand_unitary(2, seed=41)
    ops = _povm_from_unitary_s6(U)
    idx, state = measure_povm(rho, ops)
    assert idx in (0, 1)
    st_np = state.full()
    np.testing.assert_allclose(np.trace(st_np), 1.0, rtol=1e-06, atol=1e-07)
    P = np.outer(U[:, idx], U[:, idx].conj())
    np.testing.assert_allclose(st_np, P, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_dispatch_observable_vs_povm_s6_16():
    psi = _phase_ket()
    v1, p1, pr1 = measurement_statistics(psi, sigmax())
    v2, p2, pr2 = measurement_statistics_observable(psi, sigmax())
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-06, atol=1e-07)
    U = _rand_unitary(2, seed=43)
    ops = _povm_from_unitary_s6(U)
    s1, pr3 = measurement_statistics(psi, ops)
    s2, pr4 = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(pr3, pr4, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_dispatch_measure_observable_vs_povm_s6_17():
    np.random.seed(42)
    psi = _phase_ket()
    val, st = measure(psi, sigmax())
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(np.linalg.norm(st.full().ravel()), 1.0, rtol=1e-06, atol=1e-07)
    np.random.seed(42)
    U = _rand_unitary(2, seed=47)
    ops = _povm_from_unitary_s6(U)
    idx, st2 = measure(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(np.linalg.norm(st2.full().ravel()), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_verify_input_dim_mismatch_s6_18():
    psi3 = Qobj(np.array([1, 0, 0], dtype=complex).reshape(-1, 1), dims=[[3], [1]])
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi3, sigmax())
    rho3 = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError):
        measurement_statistics_observable(rho3, sigmax())

def test_qsc_noobs_r2_verify_input_non_oper_op_s6_19():
    psi = _phase_ket()
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, psi)

def test_qsc_noobs_r2_verify_input_state_not_ket_or_dm_s6_20():
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(ValueError):
        measurement_statistics_observable(sup, sigmax())

def test_qsc_noobs_r2_observable_local_unitary_covariance_s6_21():
    psi = _phase_ket()
    V = _rand_unitary(2, seed=53)
    Vq = Qobj(V, dims=[[2], [2]])
    op = sigmax()
    psi_rot = Vq * psi
    op_rot = Vq * op * Vq.dag()
    v1, _, p1 = measurement_statistics_observable(psi, op)
    v2, _, p2 = measurement_statistics_observable(psi_rot, op_rot)
    np.testing.assert_allclose(sorted(v1), sorted(v2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(p1), sorted(p2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_local_unitary_covariance_s6_22():
    psi = _phase_ket()
    V = _rand_unitary(2, seed=59)
    Vq = Qobj(V, dims=[[2], [2]])
    U = _rand_unitary(2, seed=61)
    ops = _povm_from_unitary_s6(U)
    ops_rot = [Vq * op * Vq.dag() for op in ops]
    psi_rot = Vq * psi
    _, p1 = measurement_statistics_povm(psi, ops)
    _, p2 = measurement_statistics_povm(psi_rot, ops_rot)
    np.testing.assert_allclose(p1, p2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_two_qubit_povm_statistics_s6_23():
    psi_np = np.zeros(4, dtype=complex)
    psi_np[0] = 1.0 / np.sqrt(2)
    psi_np[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    psi = Qobj(psi_np.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    bell = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0]], dtype=complex) / np.sqrt(2)
    ops = [Qobj(np.outer(bell[i], bell[i].conj()), dims=[[2, 2], [2, 2]]) for i in range(4)]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    expected = [abs(np.vdot(bell[i], psi_np)) ** 2 for i in range(4)]
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_consistent_with_statistics_s6_24():
    np.random.seed(123)
    psi = _phase_ket()
    op = sigmax()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    counts = {v: 0 for v in values}
    for _ in range(200):
        val, _ = measure_observable(psi, op)
        counts[val] += 1
    for v, p in zip(values, probs):
        empirical = counts[v] / 200
        assert abs(empirical - p) < 0.15

def test_qsc_noobs_r2_povm_measure_consistent_with_statistics_s6_25():
    np.random.seed(123)
    psi = _phase_ket()
    U = _rand_unitary(2, seed=67)
    ops = _povm_from_unitary_s6(U)
    states, probs = measurement_statistics_povm(psi, ops)
    counts = [0, 0]
    for _ in range(200):
        idx, _ = measure_povm(psi, ops)
        counts[idx] += 1
    for i, p in enumerate(probs):
        empirical = counts[i] / 200
        assert abs(empirical - p) < 0.15

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _rand_unitary_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_dm_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _phase_ket_s7():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi.reshape(-1, 1), dims=[[2], [1]])

def _phase_dm_s7():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])

def _povm_from_unitary_s7(U):
    return [Qobj(np.outer(U[:, i], U[:, i].conj()), dims=[[2], [2]]) for i in range(U.shape[1])]

def test_qsc_noobs_r2_verify_input_type_errors_s7_1():
    psi = _phase_ket_s7()
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(psi, [np.eye(2)])
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.eye(2), sigmax())
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(2))

def test_qsc_noobs_r2_two_qubit_observable_statistics_s7_2():
    psi_np = np.zeros(4, dtype=complex)
    psi_np[0] = 1.0 / np.sqrt(2)
    psi_np[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    psi = Qobj(psi_np.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    op = Qobj(np.kron(sigmaz().full(), sigmaz().full()), dims=[[2, 2], [2, 2]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    expected_proj = np.zeros((4, 4), dtype=complex)
    expected_proj[0, 0] = 1.0
    expected_proj[3, 3] = 1.0
    np.testing.assert_allclose(projectors[0].full(), expected_proj, rtol=1e-06, atol=1e-07)
