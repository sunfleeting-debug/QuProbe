# === Segment 0 ===
import pytest
from qutip.core import Qobj, QobjEvo, basis, sigmaz, sigmax
from qutip.solver.heom.bofin_solvers import HEOMResult

class _FakeADOState:
    """Minimal stand-in for an ADO state object with a ``rho`` attribute."""

    def __init__(self, rho):
        self.rho = rho

def _make_options(store_ados=False, store_states=False, store_final_state=False):
    return {'store_ados': store_ados, 'store_states': store_states, 'store_final_state': store_final_state}

def test_heom_result_post_init_store_ados_true_s0_1():
    """Lines 393-396: store_ados True initialises _final_ado_state and ado_states."""
    options = _make_options(store_ados=True)
    res = HEOMResult({}, options)
    assert res.store_ados is True
    assert res._final_ado_state is None
    assert res.ado_states == []

def test_heom_result_post_init_store_ados_false_s0_2():
    """Lines 393-394: store_ados False skips ado_states initialisation."""
    options = _make_options(store_ados=False)
    res = HEOMResult({}, options)
    assert res.store_ados is False
    assert not hasattr(res, 'ado_states')
    assert not hasattr(res, '_final_ado_state')

def test_heom_result_e_op_func_qobj_s0_3():
    """Lines 400-401: Qobj e_op returns a function computing (rho * op).tr()."""
    options = _make_options()
    res = HEOMResult({}, options)
    op = sigmaz()
    f = res._e_op_func(op)
    rho = basis(2, 0).proj()
    ado_state = _FakeADOState(rho)
    value = f(0.0, ado_state)
    assert value == pytest.approx((rho * op).tr())

def test_heom_result_e_op_func_qobjevo_s0_4():
    """Lines 402-403: QobjEvo e_op returns a function using e_op.expect."""
    options = _make_options()
    res = HEOMResult({}, options)
    op = QobjEvo(sigmaz())
    f = res._e_op_func(op)
    rho = basis(2, 0).proj()
    ado_state = _FakeADOState(rho)
    value = f(0.0, ado_state)
    assert value == pytest.approx(op.expect(0.0, rho))

def test_heom_result_e_op_func_callable_s0_5():
    """Lines 404-405: callable e_op is returned unchanged."""
    options = _make_options()
    res = HEOMResult({}, options)

    def my_op(t, state):
        return 42.0
    f = res._e_op_func(my_op)
    assert f is my_op
    assert f(0.0, None) == 42.0

def test_heom_result_e_op_func_invalid_type_s0_6():
    """Line 406: unsupported e_op type raises TypeError."""
    options = _make_options()
    res = HEOMResult({}, options)
    with pytest.raises(TypeError, match='unsupported type'):
        res._e_op_func(12345)

def test_heom_result_pre_copy_s0_7():
    """Lines 408-409: _pre_copy returns the state unchanged."""
    options = _make_options()
    res = HEOMResult({}, options)
    sentinel = object()
    assert res._pre_copy(sentinel) is sentinel

def test_heom_result_store_state_with_ados_s0_8():
    """Lines 411-414: _store_state appends rho and ado_state when store_ados."""
    options = _make_options(store_ados=True)
    res = HEOMResult({}, options)
    rho = basis(2, 0).proj()
    ado_state = _FakeADOState(rho)
    res._store_state(0.5, ado_state)
    assert len(res.states) == 1
    assert res.states[0] is rho
    assert len(res.ado_states) == 1
    assert res.ado_states[0] is ado_state

def test_heom_result_store_state_without_ados_s0_9():
    """Lines 411-413: _store_state appends rho but not ado_state when store_ados False."""
    options = _make_options(store_ados=False)
    res = HEOMResult({}, options)
    rho = basis(2, 0).proj()
    ado_state = _FakeADOState(rho)
    res._store_state(0.5, ado_state)
    assert len(res.states) == 1
    assert res.states[0] is rho
    assert not hasattr(res, 'ado_states')

def test_heom_result_store_final_state_with_ados_s0_10():
    """Lines 416-419: _store_final_state sets _final_state and _final_ado_state."""
    options = _make_options(store_ados=True)
    res = HEOMResult({}, options)
    rho = basis(2, 0).proj()
    ado_state = _FakeADOState(rho)
    res._store_final_state(1.0, ado_state)
    assert res._final_state is rho
    assert res._final_ado_state is ado_state

def test_heom_result_store_final_state_without_ados_s0_11():
    """Lines 416-418: _store_final_state sets _final_state only when store_ados False."""
    options = _make_options(store_ados=False)
    res = HEOMResult({}, options)
    rho = basis(2, 0).proj()
    ado_state = _FakeADOState(rho)
    res._store_final_state(1.0, ado_state)
    assert res._final_state is rho
    assert not hasattr(res, '_final_ado_state')

def test_heom_result_final_ado_state_from_final_s0_12():
    """Lines 422-424: final_ado_state returns _final_ado_state when set."""
    options = _make_options(store_ados=True)
    res = HEOMResult({}, options)
    rho = basis(2, 0).proj()
    ado_state = _FakeADOState(rho)
    res._store_final_state(1.0, ado_state)
    assert res.final_ado_state is ado_state

def test_heom_result_final_ado_state_from_ados_list_s0_13():
    """Lines 425-426: final_ado_state falls back to last ado_state."""
    options = _make_options(store_ados=True)
    res = HEOMResult({}, options)
    rho1 = basis(2, 0).proj()
    rho2 = basis(2, 1).proj()
    ado1 = _FakeADOState(rho1)
    ado2 = _FakeADOState(rho2)
    res._store_state(0.0, ado1)
    res._store_state(1.0, ado2)
    assert res._final_ado_state is None
    assert res.final_ado_state is ado2

def test_heom_result_final_ado_state_none_s0_14():
    """Line 427: final_ado_state returns None when nothing stored."""
    options = _make_options(store_ados=True)
    res = HEOMResult({}, options)
    assert res.final_ado_state is None

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmaz, qeye, basis, tensor
from qutip.solver.heom.bofin_solvers import HEOMSolver
from qutip.solver.heom.bofin_baths import BosonicBath, FermionicBath

def _make_bosonic_bath():
    Q = sigmaz()
    ck_real = [1.0]
    vk_real = [1.0]
    ck_imag = [0.5]
    vk_imag = [2.0]
    return BosonicBath(Q, ck_real, vk_real, ck_imag, vk_imag)

def _make_fermionic_bath():
    Q = sigmaz()
    ck_plus = [1.0]
    vk_plus = [1.0]
    ck_minus = [1.0]
    vk_minus = [1.0]
    return FermionicBath(Q, ck_plus, vk_plus, ck_minus, vk_minus)

def test_heomsolver_init_bosonic_bath_s1_1():
    """Test HEOMSolver initialization with a bosonic bath (covers lines 645-704)."""
    H = sigmaz()
    bath = _make_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=2)
    assert solver.odd_parity is False
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4
    assert solver._n_ados == len(solver.ados.labels)
    assert solver._n_exponents == len(solver.ados.exponents)
    assert solver._n_exponents == 2
    assert solver._sId is not None
    assert len(solver._spreQ) == solver._n_exponents
    assert len(solver._spostQ) == solver._n_exponents
    assert len(solver._s_pre_minus_post_Q) == solver._n_exponents
    assert len(solver._s_pre_plus_post_Q) == solver._n_exponents
    assert len(solver._spreQdag) == solver._n_exponents
    assert len(solver._spostQdag) == solver._n_exponents
    assert len(solver._s_pre_minus_post_Qdag) == solver._n_exponents
    assert len(solver._s_pre_plus_post_Qdag) == solver._n_exponents
    assert solver._init_ados_time >= 0
    assert solver._init_superop_cache_time >= 0
    assert solver._init_rhs_time >= 0
    assert solver.rhs is not None
    assert isinstance(solver.rhs, QobjEvo)

def test_heomsolver_init_odd_parity_s1_2():
    """Test HEOMSolver initialization with odd_parity=True."""
    H = sigmaz()
    bath = _make_fermionic_bath()
    solver = HEOMSolver(H, bath, max_depth=2, odd_parity=True)
    assert solver.odd_parity is True
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4
    assert solver.rhs is not None

def test_heomsolver_init_liouvillian_input_s1_3():
    """Test HEOMSolver initialization when H is already a Liouvillian."""
    from qutip.core.superoperator import liouvillian
    H = sigmaz()
    L = liouvillian(H)
    bath = _make_bosonic_bath()
    solver = HEOMSolver(L, bath, max_depth=1)
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4
    assert solver.rhs is not None

def test_heomsolver_init_invalid_hamiltonian_s1_4():
    """Test HEOMSolver raises TypeError for invalid H."""
    bath = _make_bosonic_bath()
    with pytest.raises(TypeError, match='must be a Qobj or QobjEvo'):
        HEOMSolver('not_a_qobj', bath, max_depth=1)

def test_heomsolver_init_qobjevo_hamiltonian_s1_5():
    """Test HEOMSolver initialization with a QobjEvo Hamiltonian."""
    H = QobjEvo(sigmaz())
    bath = _make_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4
    assert solver.rhs is not None

def test_heomsolver_init_time_dependent_hamiltonian_s1_6():
    """Test HEOMSolver initialization with a time-dependent Hamiltonian."""
    H = QobjEvo([sigmaz(), [sigmax(), lambda t: np.cos(t)]])
    bath = _make_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4
    assert solver.rhs is not None
    assert not solver.L_sys.isconstant

def test_heomsolver_init_multiple_baths_s1_7():
    """Test HEOMSolver initialization with multiple baths."""
    H = sigmaz()
    bath1 = _make_bosonic_bath()
    bath2 = _make_bosonic_bath()
    solver = HEOMSolver(H, [bath1, bath2], max_depth=1)
    assert solver._n_exponents == 4
    assert solver.rhs is not None

def test_heomsolver_init_options_s1_8():
    """Test HEOMSolver initialization with options."""
    H = sigmaz()
    bath = _make_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1, options={'store_states': True})
    assert solver.rhs is not None

# === Segment 2 ===
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmaz, sigmax, basis, liouvillian
from qutip.solver.heom.bofin_solvers import HSolverDL

def _make_system():
    H_sys = 0.5 * sigmaz()
    coup_op = sigmax()
    return (H_sys, coup_op)

def test_hsolverdl_basic_attributes_s2_1():
    """Test HSolverDL with bnd_cut_approx=False (default) covers lines 1312-1338."""
    H_sys, coup_op = _make_system()
    solver = HSolverDL(H_sys, coup_op, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False

def test_hsolverdl_bnd_cut_approx_hamiltonian_s2_2():
    """Test HSolverDL with bnd_cut_approx=True and Hamiltonian H_sys.

    Covers lines 1322-1338 including the branch where H_sys.type == 'oper'
    and is promoted to a Liouvillian.
    """
    H_sys, coup_op = _make_system()
    solver = HSolverDL(H_sys, coup_op, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is True
    assert solver.L_sys.shape == (4, 4)

def test_hsolverdl_bnd_cut_approx_liouvillian_s2_3():
    """Test HSolverDL with bnd_cut_approx=True and Liouvillian H_sys.

    Covers the branch where H_sys.type != 'oper' (already a Liouvillian).
    """
    H_sys, coup_op = _make_system()
    L_sys = liouvillian(H_sys)
    solver = HSolverDL(L_sys, coup_op, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is True
    assert solver.L_sys.shape == (4, 4)

def test_hsolverdl_combine_false_s2_4():
    """Test HSolverDL with combine=False to exercise that keyword path."""
    H_sys, coup_op = _make_system()
    solver = HSolverDL(H_sys, coup_op, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5, combine=False)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, destroy, qeye, tensor
from qutip.solver.heom import BosonicBath, FermionicBath, HEOMSolver, heomsolve

def _bosonic_bath():
    Q = destroy(2)
    return BosonicBath(Q, [1.0], [0.5], [0.1], [0.0])

def _fermionic_bath():
    Q = destroy(2)
    return FermionicBath(Q, [1.0], [0.5], [0.1], [0.0])

def test_heomsolve_bosonic_basic_s3_1():
    H = qeye(2)
    bath = _bosonic_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, 1, rho0, tlist)
    assert result is not None
    assert len(result.times) == len(tlist)
    assert result.states is not None
    assert len(result.states) == len(tlist)

def test_heomsolve_fermionic_basic_s3_2():
    H = qeye(2)
    bath = _fermionic_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, 1, rho0, tlist)
    assert result is not None
    assert len(result.times) == len(tlist)

def test_heomsolve_multiple_baths_s3_3():
    H = qeye(2)
    baths = [_bosonic_bath(), _fermionic_bath()]
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, baths, 1, rho0, tlist)
    assert result is not None
    assert len(result.times) == len(tlist)

def test_heomsolve_with_e_ops_s3_4():
    H = qeye(2)
    bath = _bosonic_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    e_ops = [qeye(2)]
    result = heomsolve(H, bath, 1, rho0, tlist, e_ops=e_ops)
    assert result is not None
    assert result.expect is not None
    assert len(result.expect) == len(e_ops)

def test_heomsolve_with_options_s3_5():
    H = qeye(2)
    bath = _bosonic_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    options = {'store_states': True, 'store_ados': True}
    result = heomsolve(H, bath, 1, rho0, tlist, options=options)
    assert result is not None
    assert result.states is not None
    assert result.ado_states is not None

def test_heomsolve_with_args_s3_6():
    H = qeye(2)
    bath = _bosonic_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, 1, rho0, tlist, args={})
    assert result is not None
    assert len(result.times) == len(tlist)

def test_heomsolve_ado_state_initial_s3_7():
    H = qeye(2)
    bath = _bosonic_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    solver = HEOMSolver(H, bath, 1, options={'store_ados': True})
    result = solver.run(rho0, tlist)
    ado_state = result.ado_states[-1]
    result2 = heomsolve(H, bath, 1, ado_state, tlist)
    assert result2 is not None
    assert len(result2.times) == len(tlist)

def test_heomsolve_numpy_ado_initial_s3_8():
    H = qeye(2)
    bath = _bosonic_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    solver = HEOMSolver(H, bath, 1, options={'store_ados': True})
    result = solver.run(rho0, tlist)
    ado_state = result.ado_states[-1]
    ado_array = ado_state._ado_state
    result2 = heomsolve(H, bath, 1, ado_array, tlist)
    assert result2 is not None
    assert len(result2.times) == len(tlist)

def test_heomsolve_invalid_state_type_s3_9():
    H = qeye(2)
    bath = _bosonic_bath()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        heomsolve(H, bath, 1, 'not a state', tlist)

def test_heomsolve_invalid_state_shape_s3_10():
    H = qeye(2)
    bath = _bosonic_bath()
    tlist = np.linspace(0, 0.1, 3)
    bad_state = np.zeros((2, 2, 2))
    with pytest.raises(ValueError):
        heomsolve(H, bath, 1, bad_state, tlist)

def test_heomsolve_invalid_qobj_dims_s3_11():
    H = qeye(2)
    bath = _bosonic_bath()
    tlist = np.linspace(0, 0.1, 3)
    bad_rho = tensor(basis(2, 0), basis(2, 0)) * tensor(basis(2, 0), basis(2, 0)).dag()
    with pytest.raises(ValueError):
        heomsolve(H, bath, 1, bad_rho, tlist)

# === Segment 4 ===
import pytest
from qutip.solver.heom.bofin_solvers import HierarchyADOs

class _FakeExponent:
    """Minimal stand-in for a BathExponent used to build HierarchyADOs."""

    def __init__(self, dim=None, vk=0.0, ck=1.0, ck2=None, sigma_bar_k_offset=None, tag=None, type=None):
        self.dim = dim
        self.vk = vk
        self.ck = ck
        self.ck2 = ck2
        self.sigma_bar_k_offset = sigma_bar_k_offset
        self.tag = tag
        self.type = type

def test_hierarchy_ados_idx_method_executes_missing_line_s4_1():
    """Calling HierarchyADOs.idx directly must execute the reference
    implementation (line 150) and return the correct index."""
    exponents = [_FakeExponent(dim=2), _FakeExponent(dim=2)]
    ados = HierarchyADOs(exponents, max_depth=2)
    idx_func = HierarchyADOs.idx
    for i, label in enumerate(ados.labels):
        assert idx_func(ados, label) == i
        assert ados.idx(label) == i
    assert idx_func(ados, (0, 0)) == ados.labels.index((0, 0))
    assert idx_func(ados, (1, 0)) == ados.labels.index((1, 0))
    with pytest.raises(KeyError):
        idx_func(ados, (99, 99))
