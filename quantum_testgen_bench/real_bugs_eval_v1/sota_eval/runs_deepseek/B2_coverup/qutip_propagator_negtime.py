# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, qeye, sigmax, sigmaz, destroy, liouvillian
from qutip.solver.propagator import propagator

def test_propagator_single_time_hamiltonian_s0_1():
    H = sigmaz()
    t = 1.0
    U = propagator(H, t)
    assert isinstance(U, Qobj)
    assert U.dims == H.dims
    assert (U.dag() * U - qeye(2)).norm() < 1e-05

def test_propagator_list_time_hamiltonian_s0_2():
    H = sigmaz()
    tlist = [0.0, 0.5, 1.0]
    U_list = propagator(H, tlist)
    assert isinstance(U_list, list)
    assert len(U_list) == 3
    assert (U_list[0] - qeye(2)).norm() < 1e-06
    for U in U_list:
        assert isinstance(U, Qobj)

def test_propagator_c_ops_list_s0_3():
    H = sigmaz()
    c_ops = [destroy(2)]
    t = 1.0
    U = propagator(H, t, c_ops=c_ops)
    assert isinstance(U, Qobj)
    assert U.issuper

def test_propagator_c_ops_single_s0_4():
    H = sigmaz()
    c_op = destroy(2)
    t = 1.0
    U = propagator(H, t, c_ops=c_op)
    assert isinstance(U, Qobj)
    assert U.issuper

def test_propagator_H_as_list_s0_5():
    H = [[sigmaz(), 1.0]]
    t = 1.0
    U = propagator(H, t)
    assert isinstance(U, Qobj)

def test_propagator_piecewise_single_time_s0_6():
    H = QobjEvo(sigmaz())
    t = 1.0
    piecewise_t = [0.5]
    U = propagator(H, t, piecewise_t=piecewise_t)
    assert isinstance(U, Qobj)
    assert (U.dag() * U - qeye(2)).norm() < 1e-05

def test_propagator_piecewise_list_time_s0_7():
    H = QobjEvo(sigmaz())
    tlist = [0.0, 0.5, 1.0]
    piecewise_t = [0.5]
    U_list = propagator(H, tlist, piecewise_t=piecewise_t)
    assert isinstance(U_list, list)
    assert len(U_list) == 3
    assert (U_list[0] - qeye(2)).norm() < 1e-06

def test_propagator_piecewise_with_c_ops_s0_8():
    H = QobjEvo(sigmaz())
    c_ops = [QobjEvo(destroy(2))]
    t = 1.0
    piecewise_t = [0.5]
    U = propagator(H, t, c_ops=c_ops, piecewise_t=piecewise_t)
    assert isinstance(U, Qobj)
    assert U.issuper

def test_propagator_piecewise_reuse_dt_s0_9():
    H = QobjEvo(sigmaz())
    tlist = [0.0, 0.5, 1.0, 1.5]
    piecewise_t = [0.5, 1.0]
    U_list = propagator(H, tlist, piecewise_t=piecewise_t)
    assert isinstance(U_list, list)
    assert len(U_list) == 4
    assert (U_list[0] - qeye(2)).norm() < 1e-06

def test_propagator_piecewise_liouvillian_input_s0_10():
    H = QobjEvo(liouvillian(sigmaz(), [destroy(2)]))
    t = 1.0
    piecewise_t = [0.5]
    U = propagator(H, t, piecewise_t=piecewise_t)
    assert isinstance(U, Qobj)
    assert U.issuper

def test_propagator_piecewise_times_outside_range_s0_11():
    H = QobjEvo(sigmaz())
    tlist = [0.0, 1.0]
    piecewise_t = [-1.0, 0.5, 2.0]
    U_list = propagator(H, tlist, piecewise_t=piecewise_t)
    assert isinstance(U_list, list)
    assert len(U_list) == 2

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, qeye, QobjEvo, sigmax, sigmaz, destroy, basis
from qutip.solver.propagator import Propagator
from qutip.solver.mesolve import MESolver
from qutip.solver.sesolve import SESolver
from qutip.solver.heom.bofin_solvers import HEOMSolver
from qutip.solver.multitraj import MultiTrajSolver

def test_propagator_init_with_sesolver_s1_1():
    """Passing a Solver instance directly should be accepted (line 315-316)."""
    H = sigmaz()
    solver = SESolver(H)
    prop = Propagator(solver)
    assert prop.solver is solver
    assert prop.times == [0]
    assert prop.invs == [None]
    assert len(prop.props) == 1
    assert prop.memoize == 10
    assert prop.tol == 1e-14
    assert prop.cte is True

def test_propagator_init_with_mesolver_s1_2():
    """Passing a MESolver instance directly should be accepted."""
    H = sigmaz()
    c_ops = [destroy(2)]
    solver = MESolver(H, c_ops=c_ops)
    prop = Propagator(solver)
    assert prop.solver is solver
    assert prop.unitary is False
    assert prop.cte is True

def test_propagator_init_with_hamiltonian_qobj_s1_3():
    """Passing a plain Qobj Hamiltonian should create a SESolver (line 324)."""
    H = sigmaz()
    prop = Propagator(H)
    assert isinstance(prop.solver, SESolver)
    assert prop.cte is True
    assert prop.args is None

def test_propagator_init_with_hamiltonian_and_c_ops_s1_4():
    """Passing a Hamiltonian with c_ops should create a MESolver (line 321-322)."""
    H = sigmaz()
    c_ops = [destroy(2)]
    prop = Propagator(H, c_ops=c_ops)
    assert isinstance(prop.solver, MESolver)
    assert prop.unitary is False
    assert prop.cte is True

def test_propagator_init_with_superoperator_s1_5():
    """Passing a superoperator should create a MESolver (line 321-322)."""
    from qutip import liouvillian
    L = liouvillian(sigmaz())
    prop = Propagator(L)
    assert isinstance(prop.solver, MESolver)
    assert prop.unitary is False
    assert prop.cte is True

def test_propagator_init_with_qobjevo_s1_6():
    """Passing a QobjEvo should be accepted."""
    H = QobjEvo(sigmaz())
    prop = Propagator(H)
    assert isinstance(prop.solver, SESolver)

def test_propagator_init_with_args_s1_7():
    """Passing args should be stored on the propagator."""
    H = sigmaz()
    args = {'a': 1.0}
    prop = Propagator(H, args=args)
    assert prop.args == args

def test_propagator_init_with_options_s1_8():
    """Passing options should be forwarded to the solver."""
    H = sigmaz()
    options = {'method': 'adams'}
    prop = Propagator(H, options=options)
    assert prop.solver.options['method'] == 'adams'

def test_propagator_init_memoize_minimum_s1_9():
    """memoize should be clamped to at least 3 (line 334)."""
    H = sigmaz()
    prop = Propagator(H, memoize=1)
    assert prop.memoize == 3
    prop2 = Propagator(H, memoize=0)
    assert prop2.memoize == 3
    prop3 = Propagator(H, memoize=5)
    assert prop3.memoize == 5

def test_propagator_init_tol_s1_10():
    """tol should be stored on the propagator (line 335)."""
    H = sigmaz()
    prop = Propagator(H, tol=1e-10)
    assert prop.tol == 1e-10

def test_propagator_init_with_multitraj_solver_raises_s1_11():
    """Passing a MultiTrajSolver should raise TypeError (line 307-308)."""
    mt = MultiTrajSolver.__new__(MultiTrajSolver)
    with pytest.raises(TypeError, match='Non-deterministic solvers'):
        Propagator(mt)

def test_propagator_init_with_heomsolver_raises_s1_12():
    """Passing a HEOMSolver should raise NotImplementedError (line 310-311)."""
    heom = HEOMSolver.__new__(HEOMSolver)
    with pytest.raises(NotImplementedError, match='HEOM is not supported'):
        Propagator(heom)

def test_propagator_init_non_unitary_hamiltonian_s1_13():
    """A non-Hermitian Hamiltonian should set unitary=False (line 332)."""
    H = sigmax() + 1j * sigmaz()
    prop = Propagator(H)
    assert prop.unitary is False

def test_propagator_init_time_dependent_hamiltonian_s1_14():
    """A time-dependent Hamiltonian should set cte=False (line 330)."""
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, args: t]])
    prop = Propagator(H)
    assert prop.cte is False

def test_propagator_init_solver_start_called_s1_15():
    """The solver should be started with the identity propagator (line 329)."""
    H = sigmaz()
    prop = Propagator(H)
    assert prop.props[0] == qeye(prop.solver._sys_dims)
    assert prop.times[0] == 0

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, basis, expect
from qutip.solver.propagator import Propagator

def _make_td_hamiltonian():
    return [sigmaz(), [sigmax(), lambda t, args: args.get('w', 1.0) * np.cos(t)]]

def test_propagator_call_with_args_update_s2_1():
    """Covers lines 368-373: args update resets cache and restarts solver."""
    H = _make_td_hamiltonian()
    prop = Propagator(H, args={'w': 1.0})
    U1 = prop(0.5)
    assert isinstance(U1, Qobj)
    assert prop.times != [0] or len(prop.times) >= 1
    U2 = prop(0.5, w=2.0)
    assert isinstance(U2, Qobj)
    assert prop.args == {'w': 2.0}
    assert not np.allclose(U1.full(), U2.full())
    times_before = list(prop.times)
    U3 = prop(0.5, w=2.0)
    assert np.allclose(U2.full(), U3.full())
    assert prop.times == times_before

def test_propagator_call_t_start_equals_t_s2_2():
    """Covers lines 375-377: t_start given and t == t_start."""
    H = sigmaz()
    prop = Propagator(H)
    U = prop(1.0, t_start=1.0)
    assert isinstance(U, Qobj)
    assert np.allclose(U.full(), qeye(2).full(), atol=1e-10)

def test_propagator_call_t_start_constant_s2_3():
    """Covers lines 375-379: t_start given, cte=True branch."""
    H = sigmaz()
    prop = Propagator(H)
    assert prop.cte is True
    U = prop(2.0, t_start=1.0)
    assert isinstance(U, Qobj)
    U_diff = prop(1.0)
    assert np.allclose(U.full(), U_diff.full(), atol=1e-10)

def test_propagator_call_t_start_time_dependent_s2_4():
    """Covers lines 375-382: t_start given, cte=False branch (uses _inv)."""
    H = _make_td_hamiltonian()
    prop = Propagator(H, args={'w': 1.0})
    assert prop.cte is False
    U = prop(2.0, t_start=1.0)
    assert isinstance(U, Qobj)
    U_t = prop(2.0)
    U_start = prop(1.0)
    assert np.allclose((U @ U_start).full(), U_t.full(), atol=1e-08)

def test_propagator_call_no_t_start_s2_5():
    """Covers lines 383-385: t_start falsy -> else branch."""
    H = sigmaz()
    prop = Propagator(H)
    U = prop(1.5)
    assert isinstance(U, Qobj)
    psi0 = basis(2, 0)
    psi_t = U @ psi0
    expected = (-1j * sigmaz() * 1.5).expm() @ psi0
    assert np.allclose(psi_t.full(), expected.full(), atol=1e-08)

def test_propagator_call_t_start_zero_explicit_s2_6():
    """Covers else branch when t_start=0 explicitly."""
    H = sigmaz()
    prop = Propagator(H)
    U = prop(1.0, t_start=0)
    assert isinstance(U, Qobj)
    U2 = prop(1.0)
    assert np.allclose(U.full(), U2.full(), atol=1e-10)

# === Segment 3 ===
import numpy as np
import qutip
from qutip import Qobj
from qutip.solver.propagator import propagator_steadystate

def test_propagator_steadystate_identity_s3_1():
    """Execute lines 234-239 with an identity superoperator propagator."""
    U = qutip.to_super(qutip.qeye(2))
    rho = propagator_steadystate(U)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert rho.dims == [[2], [2]]
    assert np.isclose(rho.tr(), 1.0)
    assert np.all(rho.eigenenergies() >= -1e-10)

def test_propagator_steadystate_unitary_rotation_s3_2():
    """Execute lines 234-239 with a non-trivial unitary superoperator."""
    U = qutip.to_super(qutip.Qobj(np.diag([1.0, 1j]), dims=[[2], [2]]))
    rho = propagator_steadystate(U)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert rho.dims == [[2], [2]]
    assert np.isclose(rho.tr(), 1.0)
    assert (U * qutip.operator_to_vector(rho) - qutip.operator_to_vector(rho)).norm() < 1e-10

def test_propagator_steadystate_three_level_s3_3():
    """Execute lines 234-239 with a 3-dimensional superoperator propagator."""
    U = qutip.to_super(qutip.qeye(3))
    rho = propagator_steadystate(U)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert rho.dims == [[3], [3]]
    assert np.isclose(rho.tr(), 1.0)
    assert np.all(rho.eigenenergies() >= -1e-10)

def test_propagator_steadystate_returns_hermitian_s3_4():
    """Verify the returned object is explicitly Hermitian and trace-one."""
    U = qutip.to_super(qutip.Qobj(np.diag([1.0, -1.0, 1j, -1j]), dims=[[4], [4]]))
    rho = propagator_steadystate(U)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0)
    mat = rho.full()
    assert np.allclose(mat, mat.conj().T)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, qeye, sigmaz

def _make_prop():
    from qutip.solver.propagator import Propagator
    H = sigmaz()
    return Propagator(H)

def test_compute_branch_idx_gt_zero_s4_1():
    """Cover lines 411-413: elif idx > 0 branch."""
    prop = _make_prop()
    U1 = prop(1.0)
    assert isinstance(U1, Qobj)
    prop.solver.start(qeye(prop.solver._sys_dims), 0.0)
    U2 = prop(2.0)
    assert isinstance(U2, Qobj)
    diff = (U2 * U2.dag() - qeye(prop.solver._sys_dims)).norm()
    assert diff < 0.0001

def test_compute_branch_else_backward_s4_2():
    """Cover lines 416-419: else branch (idx == 0, backward in time)."""
    prop = _make_prop()
    U1 = prop(1.0)
    assert isinstance(U1, Qobj)
    U_neg = prop(-1.0)
    assert isinstance(U_neg, Qobj)
    diff = (U_neg * U1 - qeye(prop.solver._sys_dims)).norm()
    assert diff < 0.0001
    t_state = prop.solver._integrator.get_state(copy=False)[0]
    assert abs(t_state - 0.0) < 1e-10

def test_compute_else_branch_directly_s4_3():
    """Directly exercise _compute with idx=0 and t_last > t."""
    prop = _make_prop()
    prop(1.0)
    U = prop._compute(-0.5, 0)
    assert isinstance(U, Qobj)
    t_state = prop.solver._integrator.get_state(copy=False)[0]
    assert abs(t_state - 0.0) < 1e-10

# === Segment 5 ===
import numpy as np
import pytest
from qutip.solver.propagator import Propagator
from qutip import Qobj, qeye, sigmaz, sigmax

def test_lookup_or_compute_returns_previous_entry_within_tol_s5_1():
    """
    Line 345: when t is not within tol of times[idx] but IS within tol of
    times[idx-1], the cached propagator at idx-1 must be returned without
    recomputing.
    """
    H = sigmaz()
    prop = Propagator(H, memoize=10, tol=1e-06)
    t1 = 0.5
    t2 = 1.0
    U1 = prop(t1)
    U2 = prop(t2)
    assert any((abs(t - t1) <= prop.tol for t in prop.times))
    assert any((abs(t - t2) <= prop.tol for t in prop.times))
    t = t1 + prop.tol / 2.0
    idx = np.searchsorted(prop.times, t)
    assert idx > 0
    assert abs(t - prop.times[idx - 1]) <= prop.tol
    assert not (idx < len(prop.times) and abs(t - prop.times[idx]) <= prop.tol)
    U = prop._lookup_or_compute(t)
    assert U == prop.props[idx - 1]
    assert U is prop.props[idx - 1]

def test_lookup_or_compute_previous_entry_via_call_s5_2():
    """
    Exercise line 345 through the public __call__ interface as well.
    """
    H = sigmaz()
    prop = Propagator(H, memoize=10, tol=1e-06)
    t1 = 0.3
    t2 = 0.9
    U1 = prop(t1)
    U2 = prop(t2)
    t = t1 + prop.tol / 2.0
    idx = np.searchsorted(prop.times, t)
    assert idx > 0
    assert abs(t - prop.times[idx - 1]) <= prop.tol
    assert not (idx < len(prop.times) and abs(t - prop.times[idx]) <= prop.tol)
    U = prop(t)
    assert U == prop.props[idx - 1]
    assert U is prop.props[idx - 1]

# === Segment 6 ===
import numpy as np
import pytest
from qutip.solver.propagator import Propagator
from qutip import Qobj, qeye, sigmaz, sigmax

def test_insert_removes_half_when_full_and_times_rm_idx_less_than_t_s6_1():
    """
    Exercise the branch where len(self.times) >= self.memoize and
    self.times[rm_idx] < t, so idx is decremented before deletion.
    """
    H = sigmaz()
    prop = Propagator(H, memoize=3)
    prop._insert(1.0, qeye(2), 1)
    prop._insert(2.0, qeye(2), 2)
    prop._insert(5.0, qeye(2), 3)
    assert 1.0 not in prop.times
    assert 5.0 in prop.times
    assert len(prop.times) == 3
    assert len(prop.props) == 3
    assert prop.times == sorted(prop.times)

def test_insert_removes_half_when_full_and_times_rm_idx_not_less_than_t_s6_2():
    """
    Exercise the branch where len(self.times) >= self.memoize and
    self.times[rm_idx] >= t, so idx is NOT decremented.
    """
    H = sigmaz()
    prop = Propagator(H, memoize=3)
    prop._insert(10.0, qeye(2), 1)
    prop._insert(20.0, qeye(2), 2)
    prop._insert(5.0, qeye(2), 1)
    assert 10.0 not in prop.times
    assert 5.0 in prop.times
    assert len(prop.times) == 3
    assert len(prop.props) == 3
    assert prop.times == sorted(prop.times)

def test_insert_loop_multiple_removals_s6_3():
    """
    Exercise the while loop executing more than once when memoize is small.
    """
    H = sigmaz()
    prop = Propagator(H, memoize=3)
    prop.times = [0.0, 1.0, 2.0, 3.0, 4.0]
    prop.props = [qeye(2)] * 5
    prop._insert(10.0, qeye(2), 5)
    assert len(prop.times) == 3
    assert len(prop.props) == 3
    assert 10.0 in prop.times
    assert prop.times == sorted(prop.times)

def test_insert_via_lookup_or_compute_triggers_removal_s6_4():
    """
    Exercise the missing lines through the public _lookup_or_compute path
    by computing more propagators than memoize allows.
    """
    H = sigmaz()
    prop = Propagator(H, memoize=3)
    for t in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        U = prop._lookup_or_compute(t)
        assert U is not None
    assert len(prop.times) <= 3
    assert len(prop.props) <= 3
    assert prop.times == sorted(prop.times)
