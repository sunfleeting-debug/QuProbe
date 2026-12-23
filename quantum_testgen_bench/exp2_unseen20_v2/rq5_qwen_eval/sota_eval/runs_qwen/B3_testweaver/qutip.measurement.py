# === Segment 0 ===
import pytest
import numpy as np
from qutip import Qobj, ket2dm, basis, qeye, destroy, sigmax, sigmay, sigmaz, identity
from qutip.measurement import measurement_statistics_povm

def test_measurement_statistics_povm_ket_povm_s0_1():
    """Test POVM measurement on a ket state with standard POVM operators."""
    M0 = Qobj([[1, 0], [0, np.sqrt(0.5)]])
    M1 = Qobj([[0, 0], [0, np.sqrt(0.5)]])
    state = basis(2, 0)
    states, probs = measurement_statistics_povm(state, [M0, M1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 1.0) < 1e-10
    assert abs(probs[1] - 0.0) < 1e-10

def test_measurement_statistics_povm_ket_projectors_s0_2():
    """Test measurement with projection operators on a ket state."""
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    state = basis(2, 0)
    states, probs = measurement_statistics_povm(state, [P0, P1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 1.0) < 1e-10
    assert abs(probs[1] - 0.0) < 1e-10

def test_measurement_statistics_povm_ket_kets_s0_3():
    """Test measurement with kets (converted to projectors) on a ket state."""
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    state = basis(2, 1)
    states, probs = measurement_statistics_povm(state, [k0, k1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 0.0) < 1e-10
    assert abs(probs[1] - 1.0) < 1e-10

def test_measurement_statistics_povm_density_matrix_s0_4():
    """Test POVM measurement on a density matrix state."""
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    state = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    states, probs = measurement_statistics_povm(state, [P0, P1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 0.5) < 1e-10
    assert abs(probs[1] - 0.5) < 1e-10

def test_measurement_statistics_povm_density_matrix_kets_s0_5():
    """Test measurement with kets on a density matrix state."""
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    state = ket2dm(basis(2, 0))
    states, probs = measurement_statistics_povm(state, [k0, k1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 1.0) < 1e-10
    assert abs(probs[1] - 0.0) < 1e-10

def test_measurement_statistics_povm_invalid_ops_not_sum_to_identity_s0_6():
    """Test that an error is raised when operators don't sum to identity."""
    P0 = basis(2, 0) * basis(2, 0).dag()
    state = basis(2, 0)
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(state, [P0])

def test_measurement_statistics_povm_three_level_system_s0_7():
    """Test POVM measurement on a 3-level system."""
    P0 = basis(3, 0) * basis(3, 0).dag()
    P1 = basis(3, 1) * basis(3, 1).dag()
    P2 = basis(3, 2) * basis(3, 2).dag()
    state = basis(3, 1)
    states, probs = measurement_statistics_povm(state, [P0, P1, P2])
    assert len(states) == 3
    assert len(probs) == 3
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 0.0) < 1e-10
    assert abs(probs[1] - 1.0) < 1e-10
    assert abs(probs[2] - 0.0) < 1e-10

def test_measurement_statistics_povm_superposition_state_s0_8():
    """Test measurement on a superposition state."""
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    state = (basis(2, 0) + basis(2, 1)).unit()
    states, probs = measurement_statistics_povm(state, [P0, P1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 0.5) < 1e-10
    assert abs(probs[1] - 0.5) < 1e-10

def test_measurement_statistics_povm_with_tol_s0_9():
    """Test that tol parameter affects probability rounding."""
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    state = basis(2, 0)
    states, probs = measurement_statistics_povm(state, [P0, P1], tol=0.1)
    assert len(states) == 2
    assert len(probs) == 2
    assert probs[1] == 0.0 or abs(probs[1]) < 0.1

def test_measurement_statistics_povm_nontrivial_povm_s0_10():
    """Test with a non-trivial POVM (non-projective)."""
    M0 = Qobj([[1, 0], [0, np.sqrt(0.5)]])
    M1 = Qobj([[0, 0], [0, np.sqrt(0.5)]])
    state = (basis(2, 0) + basis(2, 1)).unit()
    states, probs = measurement_statistics_povm(state, [M0, M1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 0.75) < 1e-10
    assert abs(probs[1] - 0.25) < 1e-10

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, destroy, sigmaz, sigmax, ket2dm, rand_ket
from qutip.measurement import measure_povm

def test_measure_povm_with_ket_s1_1():
    """Test measure_povm with a ket state and projection operators."""
    psi = basis(2, 0)
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    index, state = measure_povm(psi, [P0, P1])
    assert index in [0, 1]
    assert isinstance(state, Qobj)
    assert index == 0
    overlap = basis(2, 0).dag() * state
    assert abs(overlap - 1.0) < 1e-10

def test_measure_povm_with_density_matrix_s1_2():
    """Test measure_povm with a density matrix state."""
    psi = basis(2, 0)
    rho = ket2dm(psi)
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    index, state = measure_povm(rho, [P0, P1])
    assert index in [0, 1]
    assert isinstance(state, Qobj)
    assert index == 0
    assert state.type == 'oper'

def test_measure_povm_with_kets_as_ops_s1_3():
    """Test measure_povm where ops are kets (transformed to projectors)."""
    psi = basis(2, 0)
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    index, state = measure_povm(psi, [k0, k1])
    assert index in [0, 1]
    assert isinstance(state, Qobj)
    assert index == 0

def test_measure_povm_superposition_state_s1_4():
    """Test measure_povm with a superposition state - should probabilistically return 0 or 1."""
    psi = (basis(2, 0) + basis(2, 1)).unit()
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    indices = set()
    for _ in range(100):
        index, state = measure_povm(psi, [P0, P1])
        indices.add(index)
        assert index in [0, 1]
        assert isinstance(state, Qobj)
    assert 0 in indices
    assert 1 in indices

def test_measure_povm_with_povm_operators_s1_5():
    """Test measure_povm with general POVM operators (not just projectors)."""
    psi = basis(3, 0)
    M0 = basis(3, 0) * basis(3, 0).dag()
    M1 = basis(3, 1) * basis(3, 1).dag()
    M2 = basis(3, 2) * basis(3, 2).dag()
    index, state = measure_povm(psi, [M0, M1, M2])
    assert index in [0, 1, 2]
    assert isinstance(state, Qobj)
    assert index == 0

def test_measure_povm_collapsed_state_is_normalized_s1_6():
    """Test that the collapsed state is properly normalized."""
    psi = (basis(2, 0) + basis(2, 1)).unit()
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    index, state = measure_povm(psi, [P0, P1])
    tr = state.dag() * state
    assert abs(tr - 1.0) < 1e-10

# === Segment 2 ===
import pytest
import numpy as np
from qutip import Qobj, sigmax, sigmay, sigmaz, basis, qdiags
from qutip.measurement import _verify_input

def test_valid_op_and_ket_s2_1():
    """op is an operator Qobj, state is a ket Qobj with compatible dims."""
    op = sigmaz()
    state = basis(2, 0)
    _verify_input(op, state)

def test_valid_op_and_density_matrix_s2_2():
    """op is an operator Qobj, state is a density matrix Qobj with matching dims."""
    op = sigmaz()
    state = basis(2, 0) * basis(2, 0).dag()
    _verify_input(op, state)

def test_op_not_qobj_s2_3():
    """op is not a Qobj, should raise TypeError."""
    op = 'not a qobj'
    state = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input(op, state)

def test_op_not_operator_or_ket_s2_4():
    """op is a Qobj but not an operator or ket (e.g., a bra), should raise ValueError."""
    bra = basis(2, 0).dag()
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        _verify_input(bra, state)

def test_state_not_qobj_s2_5():
    """state is not a Qobj, should raise TypeError."""
    op = sigmaz()
    state = [1, 0]
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(op, state)

def test_state_ket_incompatible_dims_s2_6():
    """state is a ket but dims are incompatible with op, should raise ValueError."""
    op = sigmaz()
    state = basis(3, 0)
    with pytest.raises(ValueError, match='op and state dims should be compatible when state is a ket'):
        _verify_input(op, state)

def test_state_density_matrix_mismatched_dims_s2_7():
    """state is a density matrix but dims don't match op, should raise ValueError."""
    op = sigmaz()
    state = basis(3, 0) * basis(3, 0).dag()
    with pytest.raises(ValueError, match='op and state dims should match when state is a density matrix'):
        _verify_input(op, state)

def test_state_neither_ket_nor_oper_s2_8():
    """state is a Qobj but neither a ket nor a density matrix, should raise ValueError."""
    op = sigmaz()
    state = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(op, state)

def test_valid_op_and_ket_same_dims_different_system_s2_9():
    """op and state are kets with compatible dims (op._dims.from_ == state._dims.to_)."""
    op = basis(2, 0)
    state = basis(2, 0)
    op2 = sigmaz()
    state2 = basis(2, 0)
    _verify_input(op2, state2)

def test_op_is_integer_s2_10():
    """op is an integer, should raise TypeError."""
    state = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input(42, state)

def test_state_is_none_s2_11():
    """state is None, should raise TypeError."""
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(op, None)

def test_valid_identity_and_ket_s2_12():
    """Identity operator with a ket state."""
    op = Qobj(np.eye(2))
    state = basis(2, 1)
    _verify_input(op, state)

def test_valid_density_matrix_matching_s2_13():
    """Density matrix state with matching dims to operator."""
    op = Qobj(np.eye(2))
    psi = basis(2, 0)
    state = psi * psi.dag()
    _verify_input(op, state)

# === Segment 3 ===
import pytest
import numpy as np
from qutip import Qobj, basis, sigmaz
from qutip.measurement import measurement_statistics_observable

def test_measurement_statistics_observable_reaches_line_240_s3_1():
    """Test that measurement_statistics_observable reaches line 240 by using
    an observable with distinct eigenvalues."""
    op = sigmaz()
    state = basis(2, 0)
    eigenvalues, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(eigenvalues) > 0
    assert len(projectors) > 0
    assert len(probabilities) > 0
    assert len(eigenvalues) == 1
    assert len(probabilities) == 1
    assert len(projectors) == 1
    assert np.isclose(eigenvalues[0], 1.0)
    assert np.isclose(probabilities[0], 1.0)
    assert np.isclose(sum(probabilities), 1.0)

# === Segment 4 ===
import pytest
import numpy as np
from qutip import Qobj, basis, sigmaz
from qutip.measurement import measure_observable

def test_measure_observable_reaches_isket_check_s4_1():
    """Test that measure_observable reaches the state.isket check at line 330."""
    state = basis(2, 0)
    op = sigmaz()
    result = measure_observable(state, op)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 2
    eigenvalue, collapsed_state = result
    assert isinstance(eigenvalue, (float, np.floating))
    assert isinstance(collapsed_state, Qobj)
    assert eigenvalue == pytest.approx(1.0)
    assert collapsed_state.isket

# === Segment 5 ===
import pytest
from qutip import Qobj, basis, qeye
from qutip.measurement import measure

def test_measure_with_qobj_ops_s5_1():
    """Test that measure function reaches line 444 with Qobj as ops parameter."""
    state = basis(2, 0)
    op = qeye(2)
    result = measure(state, op)
    assert result is not None
    assert len(result) > 0

# === Segment 6 ===
import pytest
import numpy as np
from qutip import Qobj, basis, qeye
from qutip.measurement import measurement_statistics_povm

def test_measurement_statistics_povm_dm_non_hermitian_complex_trace_s6_1():
    """Test that _measurement_statistics_povm_dm raises TypeError when 
    the density matrix is non-Hermitian (producing complex trace).
    This executes line 126: if np.abs(np.imag(p)) > tol:
    """
    dm = Qobj([[0.5 + 0.5j, 0], [0, 0.5]])
    op = Qobj([[1, 0], [0, 1]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(dm, [op])

def test_measurement_statistics_povm_dm_complex_operator_non_hermitian_s6_2():
    """Alternative test: non-Hermitian density matrix with complex off-diagonal,
    using a projector operator to still get complex trace."""
    dm = Qobj([[0.5, 0.3j], [0, 0.5]])
    op = Qobj([[1, 0], [0, 1]])
    dm2 = Qobj([[0.3 + 0.2j, 0.3j], [0, 0.7]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(dm2, [op])

# === Segment 7 ===
import pytest
import numpy as np
from qutip import Qobj, basis, sigmaz
from qutip.measurement import measurement_statistics_observable

def test_measurement_statistics_observable_reaches_line_244_s7_1():
    """Test that measurement_statistics_observable reaches line 244 by using
    a non-Hermitian density matrix that produces a complex probability."""
    op = sigmaz()
    rho_data = np.array([[0.5 + 0.5j, 0.0], [0.0, 0.5 - 0.5j]], dtype=complex)
    rho_data = np.array([[0.5 + 0.5j, 0.3], [0.1, 0.5 - 0.5j]], dtype=complex)
    state = Qobj(rho_data)
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, op)

# === Segment 8 ===
def test_measurement_statistics_povm_dm_complex_dtype_s8_1():
    """Test that line 128 (p = np.real(p)) is executed when trace is complex dtype."""
    from qutip import Qobj, ket2dm, basis
    import numpy as np
    from qutip.measurement import measurement_statistics_povm
    rho = ket2dm(basis(2, 0))
    M0 = Qobj(np.array([[1 + 0j, 0], [0, 0]]))
    M1 = Qobj(np.array([[0 + 0j, 0], [0, 1 + 0j]]))
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 1.0) < 1e-10
    assert abs(probs[1] - 0.0) < 1e-10

# === Segment 9 ===
def test_measurement_statistics_povm_dm_complex_trace_s9_1():
    """Test that line 128 (p = np.real(p)) is executed when trace has complex dtype."""
    from qutip import Qobj, ket2dm, basis
    import numpy as np
    from qutip.measurement import measurement_statistics_povm
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = ket2dm(psi)
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 0.5) < 1e-10
    assert abs(probs[1] - 0.5) < 1e-10

# === Segment 10 ===
import pytest
import numpy as np
from qutip import Qobj, basis, sigmaz, ket2dm
from qutip.measurement import measurement_statistics_observable

def test_measurement_statistics_observable_reaches_line_246_s10_1():
    """Test that measurement_statistics_observable reaches line 246 by using
    a density matrix state that causes expect() to return a complex number
    with negligible imaginary part."""
    psi = basis(2, 0)
    rho = ket2dm(psi)
    op = sigmaz()
    eigenvalues, projectors, probabilities = measurement_statistics_observable(rho, op)
    assert len(eigenvalues) > 0
    assert len(projectors) > 0
    assert len(probabilities) > 0
    assert np.isclose(eigenvalues[0], 1.0)
    assert np.isclose(probabilities[0], 1.0)
    assert np.isclose(sum(probabilities), 1.0)

# === Segment 11 ===
import pytest
import numpy as np
from qutip import Qobj, basis, sigmax, sigmay, ket2dm
from qutip.measurement import measurement_statistics_observable

def test_measurement_statistics_observable_reaches_line_246_s11_1():
    """Test that measurement_statistics_observable reaches line 246 by creating
    a scenario where expect() returns a complex number with negligible imaginary part."""
    psi_0 = basis(2, 0)
    psi_1 = basis(2, 1)
    psi = (psi_0 + 1j * psi_1) / np.sqrt(2)
    op = sigmax()
    eigenvalues, projectors, probabilities = measurement_statistics_observable(psi, op)
    assert len(eigenvalues) > 0
    assert len(projectors) > 0
    assert len(probabilities) > 0
    assert np.isclose(sum(probabilities), 1.0)
    for prob in probabilities:
        assert 0 <= prob <= 1

# === Segment 12 ===
import pytest
import numpy as np
from qutip import Qobj, basis, sigmaz, ket2dm
from qutip.measurement import measure_observable

def test_measure_observable_executes_line_333_s12_1():
    """Test that measure_observable executes line 333 by passing a density matrix state."""
    ket_state = basis(2, 0)
    state = ket2dm(ket_state)
    assert not state.isket
    op = sigmaz()
    result = measure_observable(state, op)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 2
    eigenvalue, collapsed_state = result
    assert isinstance(eigenvalue, (float, np.floating))
    assert isinstance(collapsed_state, Qobj)
    assert eigenvalue == pytest.approx(1.0)

# === Segment 13 ===
import pytest
import numpy as np
from qutip import Qobj, basis
from qutip.measurement import measurement_statistics

def test_measurement_statistics_dispatches_to_povm_s13_1():
    """Test that measurement_statistics dispatches to measurement_statistics_povm
    when ops is a list (not a single Qobj), executing line 411."""
    M0 = Qobj([[1, 0], [0, np.sqrt(0.5)]])
    M1 = Qobj([[0, 0], [0, np.sqrt(0.5)]])
    state = basis(2, 0)
    states, probs = measurement_statistics(state, [M0, M1])
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    assert abs(probs[0] - 1.0) < 1e-10
    assert abs(probs[1] - 0.0) < 1e-10

# === Segment 14 ===
import pytest
from qutip import Qobj, basis, qeye
from qutip.measurement import measure

def test_measure_with_list_ops_s14_1():
    """Test that measure function reaches line 447 with a list of operators as ops parameter."""
    state = basis(2, 0)
    op0 = basis(2, 0) * basis(2, 0).dag()
    op1 = basis(2, 1) * basis(2, 1).dag()
    ops = [op0, op1]
    result = measure(state, ops)
    assert result is not None
    assert len(result) > 0
