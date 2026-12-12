# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.measurement import measure_povm

def _ket_ops():
    return [qutip.ket2dm(qutip.basis(2, 0)), qutip.ket2dm(qutip.basis(2, 1))]

def test_measure_povm_returns_index_and_state_s0_1():
    state = qutip.basis(2, 0)
    ops = _ket_ops()
    index, new_state = measure_povm(state, ops)
    assert index in (0, 1)
    assert isinstance(new_state, qutip.Qobj)

def test_measure_povm_deterministic_outcome_s0_2():
    state = qutip.basis(2, 0)
    ops = _ket_ops()
    for _ in range(20):
        index, new_state = measure_povm(state, ops)
        assert index == 0
        assert new_state == qutip.basis(2, 0)

def test_measure_povm_deterministic_outcome_one_s0_3():
    state = qutip.basis(2, 1)
    ops = _ket_ops()
    for _ in range(20):
        index, new_state = measure_povm(state, ops)
        assert index == 1
        assert new_state == qutip.basis(2, 1)

def test_measure_povm_density_matrix_input_s0_4():
    state = qutip.ket2dm(qutip.basis(2, 0))
    ops = _ket_ops()
    index, new_state = measure_povm(state, ops)
    assert index == 0
    assert new_state.isket is False
    assert new_state.isoper is True

def test_measure_povm_ket_input_returns_ket_s0_5():
    state = qutip.basis(2, 0)
    ops = _ket_ops()
    index, new_state = measure_povm(state, ops)
    assert new_state.isket is True

def test_measure_povm_superposition_statistics_s0_6():
    state = (qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    ops = _ket_ops()
    counts = {0: 0, 1: 0}
    n = 2000
    for _ in range(n):
        index, _ = measure_povm(state, ops)
        counts[index] += 1
    assert abs(counts[0] / n - 0.5) < 0.1
    assert abs(counts[1] / n - 0.5) < 0.1

def test_measure_povm_with_kets_as_ops_s0_7():
    state = qutip.basis(2, 0)
    ops = [qutip.basis(2, 0), qutip.basis(2, 1)]
    index, new_state = measure_povm(state, ops)
    assert index == 0
    assert new_state == qutip.basis(2, 0)

def test_measure_povm_tol_argument_s0_8():
    state = qutip.basis(2, 0)
    ops = _ket_ops()
    index, new_state = measure_povm(state, ops, tol=1e-10)
    assert index == 0

def test_measure_povm_three_outcome_povm_s0_9():
    kets = [qutip.basis(3, i) for i in range(3)]
    ops = [qutip.ket2dm(k) for k in kets]
    state = qutip.basis(3, 2)
    index, new_state = measure_povm(state, ops)
    assert index == 2
    assert new_state == qutip.basis(3, 2)

def test_measure_povm_index_is_int_like_s0_10():
    state = qutip.basis(2, 0)
    ops = _ket_ops()
    index, _ = measure_povm(state, ops)
    assert int(index) == index

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, ket2dm, identity
from qutip.measurement import measurement_statistics

def test_measurement_statistics_observable_dispatch_s1_1():
    """Test that a Qobj observable dispatches to observable statistics."""
    state = basis(2, 0)
    values, states, probabilities = measurement_statistics(state, sigmaz())
    assert len(values) == len(states) == len(probabilities)
    assert len(values) >= 1
    assert np.isclose(sum(probabilities), 1.0)
    idx = int(np.argmax(probabilities))
    assert np.isclose(probabilities[idx], 1.0)
    assert np.isclose(values[idx], 1.0)

def test_measurement_statistics_observable_superposition_s1_2():
    """Test observable statistics on a superposition state."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, states, probabilities = measurement_statistics(state, sigmaz())
    assert np.isclose(sum(probabilities), 1.0)
    assert np.allclose(sorted(probabilities), [0.5, 0.5])

def test_measurement_statistics_povm_dispatch_s1_3():
    """Test that an iterable of operators dispatches to POVM statistics."""
    state = basis(2, 0)
    M0 = basis(2, 0).proj()
    M1 = basis(2, 1).proj()
    result = measurement_statistics(state, [M0, M1])
    assert len(result) == 2
    states, probabilities = result
    assert len(probabilities) == 2
    assert np.isclose(sum(probabilities), 1.0)
    assert np.isclose(probabilities[0], 1.0)
    assert np.isclose(probabilities[1], 0.0)

def test_measurement_statistics_povm_kets_s1_4():
    """Test POVM statistics when ops are kets (transformed to projectors)."""
    state = basis(2, 0)
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    result = measurement_statistics(state, [k0, k1])
    assert len(result) == 2
    states, probabilities = result
    assert len(probabilities) == 2
    assert np.isclose(sum(probabilities), 1.0)
    assert np.isclose(probabilities[0], 1.0)

def test_measurement_statistics_povm_density_matrix_s1_5():
    """Test POVM statistics on a density matrix state."""
    state = ket2dm(basis(2, 0))
    M0 = basis(2, 0).proj()
    M1 = basis(2, 1).proj()
    states, probabilities = measurement_statistics(state, [M0, M1])
    assert np.isclose(sum(probabilities), 1.0)
    assert np.isclose(probabilities[0], 1.0)

def test_measurement_statistics_observable_density_matrix_s1_6():
    """Test observable statistics on a density matrix."""
    state = ket2dm(basis(2, 0))
    values, states, probabilities = measurement_statistics(state, sigmaz())
    assert np.isclose(sum(probabilities), 1.0)
    idx = int(np.argmax(probabilities))
    assert np.isclose(probabilities[idx], 1.0)
    assert np.isclose(values[idx], 1.0)

def test_measurement_statistics_tol_parameter_s1_7():
    """Test that the tol parameter is accepted."""
    state = basis(2, 0)
    values, states, probabilities = measurement_statistics(state, sigmaz(), tol=1e-10)
    assert np.isclose(sum(probabilities), 1.0)

# === Segment 2 ===
import pytest
import qutip
from qutip import Qobj
from qutip.measurement import _verify_input

def test_verify_input_valid_ket_s2_1():
    op = qutip.sigmax()
    state = qutip.basis(2, 0)
    _verify_input(op, state)

def test_verify_input_valid_density_matrix_s2_2():
    op = qutip.sigmax()
    state = qutip.ket2dm(qutip.basis(2, 0))
    _verify_input(op, state)

def test_verify_input_op_not_qobj_s2_3():
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input('not a qobj', qutip.basis(2, 0))

def test_verify_input_op_not_oper_s2_4():
    op = qutip.basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        _verify_input(op, qutip.basis(2, 0))

def test_verify_input_state_not_qobj_s2_5():
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(qutip.sigmax(), 'not a qobj')

def test_verify_input_ket_dims_incompatible_s2_6():
    op = qutip.sigmax()
    state = qutip.basis(3, 0)
    with pytest.raises(ValueError, match='op and state dims should be compatible when state is a ket'):
        _verify_input(op, state)

def test_verify_input_density_matrix_dims_mismatch_s2_7():
    op = qutip.sigmax()
    state = qutip.ket2dm(qutip.basis(3, 0))
    with pytest.raises(ValueError, match='op and state dims should match when state is a density matrix'):
        _verify_input(op, state)

def test_verify_input_state_not_ket_or_oper_s2_8():
    op = qutip.sigmax()
    state = qutip.basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(op, state)

def test_verify_input_ket_dims_compatible_but_different_s2_9():
    op = qutip.tensor(qutip.sigmax(), qutip.qeye(2))
    state = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    _verify_input(op, state)

def test_verify_input_density_matrix_dims_match_s2_10():
    op = qutip.tensor(qutip.sigmax(), qutip.qeye(2))
    state = qutip.ket2dm(qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)))
    _verify_input(op, state)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj
from qutip.measurement import measurement_statistics_observable

def test_measurement_statistics_observable_non_hermitian_dm_s3_1():
    """Test that measurement_statistics_observable raises TypeError for non-Hermitian density matrix with complex probability."""
    rho_data = np.array([[0.5 + 0.1j, 0.3], [0.2, 0.5 + 0.1j]], dtype=complex)
    state = Qobj(rho_data, dims=[[2], [2]])
    op = Qobj(np.eye(2, dtype=complex), dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, op, tol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import basis, sigmaz, Qobj
from qutip.measurement import measure_observable

def test_measure_observable_ket_reaches_isket_check_s4_1():
    """
    Test that measure_observable reaches the `if state.isket:` branch
    (line 330) when called with a ket state and a valid observable.
    """
    state = basis(2, 0)
    op = sigmaz()
    result = measure_observable(state, op)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 2
    eigenvalue, new_state = result
    assert isinstance(eigenvalue, (int, float, complex, np.number))
    assert isinstance(new_state, Qobj)
    assert new_state.isket

# === Segment 5 ===
import pytest
import numpy as np
from qutip import Qobj, basis, sigmaz, sigmax
from qutip.measurement import measure

def test_measure_reaches_isinstance_check_s5_1():
    """
    Test that measure() reaches the isinstance(ops, Qobj) check at line 444.
    
    This test calls measure() with a valid quantum state and a Qobj observable,
    ensuring execution reaches the target line and takes the True branch.
    """
    state = basis(2, 0)
    observable = sigmaz()
    result = measure(state, observable)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0] == 1.0
    assert result[1] == state

def test_measure_with_povm_ops_s5_2():
    """
    Test that measure() reaches the isinstance(ops, Qobj) check at line 444
    and takes the False branch when ops is a list of Qobjs (POVM).
    """
    state = basis(2, 0)
    povm_ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    result = measure(state, povm_ops)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0] == 0
    assert result[1] == state

# === Segment 6 ===
import pytest
import numpy as np
from qutip import Qobj, qeye
from qutip.measurement import _measurement_statistics_povm_dm

def test_measurement_statistics_povm_dm_non_hermitian_s6_1():
    """
    Test that _measurement_statistics_povm_dm raises TypeError when the
    density matrix is non-Hermitian, leading to a complex probability with
    non-zero imaginary part.
    """
    rho = Qobj([[1j, 0], [0, 0]])
    ops = [qeye(2)]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        _measurement_statistics_povm_dm(rho, ops)

# === Segment 7 ===
import pytest
import qutip
from qutip.measurement import measurement_statistics_povm

def test_measurement_statistics_povm_raises_when_ops_dont_sum_to_identity_s7_1():
    """
    Reaches the ValueError branch at line 183 of measurement_statistics_povm.

    A single POVM element 0.5 * I yields E = op.dag() * op = 0.25 * I,
    whose sum is 0.25 * I, which is not equal to the identity. This must
    trigger the "measurement operators must sum to identity" error.
    """
    state = qutip.basis(2, 0)
    ops = [0.5 * qutip.qeye(2)]
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(state, ops)

# === Segment 8 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmaz, ket2dm
from qutip.measurement import measure_observable

def test_measure_observable_density_matrix_reaches_line_333_s8_1():
    """
    Test measure_observable with a density matrix state.

    Line 333 is in the `else` branch of `if state.isket:`, so we need
    a density matrix (isket == False) to reach it. The line computes:
        state = (projectors[i] * state * projectors[i]) / probabilities[i]
    """
    psi = (basis(2, 0) + basis(2, 1)).unit()
    state = ket2dm(psi)
    assert not state.isket, 'State must be a density matrix to reach line 333'
    op = sigmaz()
    result = measure_observable(state, op)
    value, post_state = result
    assert isinstance(post_state, Qobj)
    assert post_state.type == 'oper'
    assert post_state.isherm
    assert np.isclose(post_state.tr(), 1.0)
    diag = np.real(np.diag(post_state.full()))
    assert np.allclose(sorted(diag), [0.0, 1.0])

def test_measure_observable_mixed_density_matrix_s8_2():
    """
    Additional coverage: a genuinely mixed density matrix also reaches line 333.
    """
    state = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    assert not state.isket
    op = sigmaz()
    value, post_state = measure_observable(state, op)
    assert isinstance(post_state, Qobj)
    assert post_state.type == 'oper'
    assert post_state.isherm
    assert np.isclose(post_state.tr(), 1.0)

# === Segment 9 ===
import numpy as np
import qutip
from qutip.measurement import measure_povm

def test_measure_povm_complex_density_matrix_executes_real_conversion_s9_1():
    state = (qutip.basis(2, 0) + 1j * qutip.basis(2, 1)).unit()
    dm = qutip.ket2dm(state)
    assert np.iscomplexobj(dm.full())
    ops = [qutip.ket2dm(qutip.basis(2, 0)), qutip.ket2dm(qutip.basis(2, 1))]
    index, new_state = measure_povm(dm, ops)
    assert index in (0, 1)
    assert isinstance(new_state, qutip.Qobj)
    assert new_state.isoper is True

# === Segment 10 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, ket2dm, identity
from qutip.measurement import measurement_statistics

def test_measurement_statistics_observable_density_matrix_s10_1():
    """
    Test observable statistics on a density matrix state.

    Using a density matrix (rather than a ket) makes ``expect`` return a
    complex number, so ``np.iscomplexobj(probability)`` is True.  Because
    the density matrix is Hermitian, the imaginary part is (numerically)
    zero, so the code does not raise and instead executes
    ``probability = np.real(probability)`` (line 246).
    """
    state = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    values, states, probabilities = measurement_statistics(state, sigmaz())
    assert np.isclose(sum(probabilities), 1.0)
    assert np.allclose(sorted(probabilities), [0.5, 0.5])
    for p in probabilities:
        assert not np.iscomplexobj(p)
        assert np.isreal(p)
    assert np.allclose(sorted(values), [-1.0, 1.0])
