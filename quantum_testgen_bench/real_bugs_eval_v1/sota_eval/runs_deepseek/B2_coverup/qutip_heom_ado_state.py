# === Segment 0 ===
import pytest
import qutip
from qutip.core import Qobj, QobjEvo
from qutip.solver.heom.bofin_solvers import HEOMResult

class _FakeAdoState:
    """Minimal stand-in for an ADO state object with a ``rho`` attribute."""

    def __init__(self, rho):
        self.rho = rho

def _make_result(store_ados=True):
    """Create a HEOMResult instance with the given store_ados option."""
    options = {'store_ados': store_ados, 'store_states': True, 'store_final_state': True, 'normalize_output': False, 'progress_bar': False}
    result = HEOMResult([], options)
    result._post_init()
    return result

def test_heom_result_post_init_sets_attributes_s0_1():
    result = _make_result(store_ados=True)
    assert result.store_ados is True
    assert result._final_ado_state is None
    assert result.ado_states == []

def test_heom_result_e_op_func_with_qobj_s0_2():
    result = _make_result()
    rho = qutip.basis(2, 0).proj()
    ado_state = _FakeAdoState(rho)
    e_op = qutip.sigmax()
    func = result._e_op_func(e_op)
    assert callable(func)
    value = func(0.0, ado_state)
    assert value == pytest.approx((rho * e_op).tr())

def test_heom_result_e_op_func_with_qobjevo_s0_3():
    result = _make_result()
    rho = qutip.basis(2, 0).proj()
    ado_state = _FakeAdoState(rho)
    e_op = QobjEvo(qutip.sigmax())
    func = result._e_op_func(e_op)
    assert callable(func)
    value = func(0.0, ado_state)
    assert value == pytest.approx(e_op.expect(0.0, rho))

def test_heom_result_e_op_func_with_callable_s0_4():
    result = _make_result()

    def my_func(t, ado_state):
        return 42.0
    func = result._e_op_func(my_func)
    assert func is my_func
    assert func(0.0, None) == 42.0

def test_heom_result_e_op_func_with_unsupported_type_s0_5():
    result = _make_result()
    with pytest.raises(TypeError):
        result._e_op_func('not a valid e_op')

def test_heom_result_pre_copy_returns_state_s0_6():
    result = _make_result()
    sentinel = object()
    assert result._pre_copy(sentinel) is sentinel

def test_heom_result_store_state_with_store_ados_true_s0_7():
    result = _make_result(store_ados=True)
    rho = qutip.basis(2, 0).proj()
    ado_state = _FakeAdoState(rho)
    result._store_state(0.5, ado_state)
    assert len(result.states) == 1
    assert result.states[0] is rho
    assert len(result.ado_states) == 1
    assert result.ado_states[0] is ado_state

def test_heom_result_store_state_with_store_ados_false_s0_8():
    result = _make_result(store_ados=False)
    rho = qutip.basis(2, 0).proj()
    ado_state = _FakeAdoState(rho)
    result._store_state(0.5, ado_state)
    assert len(result.states) == 1
    assert result.states[0] is rho
    assert result.ado_states == []

def test_heom_result_store_final_state_with_store_ados_true_s0_9():
    result = _make_result(store_ados=True)
    rho = qutip.basis(2, 0).proj()
    ado_state = _FakeAdoState(rho)
    result._store_final_state(1.0, ado_state)
    assert result._final_state is rho
    assert result._final_ado_state is ado_state

def test_heom_result_store_final_state_with_store_ados_false_s0_10():
    result = _make_result(store_ados=False)
    rho = qutip.basis(2, 0).proj()
    ado_state = _FakeAdoState(rho)
    result._store_final_state(1.0, ado_state)
    assert result._final_state is rho
    assert result._final_ado_state is None

def test_heom_result_final_ado_state_returns_final_when_set_s0_11():
    result = _make_result(store_ados=True)
    rho = qutip.basis(2, 0).proj()
    ado_state = _FakeAdoState(rho)
    result._store_final_state(1.0, ado_state)
    assert result.final_ado_state is ado_state

def test_heom_result_final_ado_state_returns_last_stored_s0_12():
    result = _make_result(store_ados=True)
    rho1 = qutip.basis(2, 0).proj()
    rho2 = qutip.basis(2, 1).proj()
    ado1 = _FakeAdoState(rho1)
    ado2 = _FakeAdoState(rho2)
    result._store_state(0.0, ado1)
    result._store_state(1.0, ado2)
    assert result._final_ado_state is None
    assert result.final_ado_state is ado2

def test_heom_result_final_ado_state_returns_none_when_empty_s0_13():
    result = _make_result(store_ados=True)
    assert result._final_ado_state is None
    assert result.ado_states == []
    assert result.final_ado_state is None

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmaz, qeye, basis, tensor
from qutip.core import data as _data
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
    H = sigmaz()
    bath = _make_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=2)
    assert solver.odd_parity is False
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4
    assert solver._n_ados == len(solver.ados.labels)
    assert solver._n_exponents == len(solver.ados.exponents)
    assert solver._n_exponents == 2
    assert solver._sId.shape == (4, 4)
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

def test_heomsolver_init_fermionic_bath_odd_parity_s1_2():
    H = sigmaz()
    bath = _make_fermionic_bath()
    solver = HEOMSolver(H, bath, max_depth=2, odd_parity=True)
    assert solver.odd_parity is True
    assert solver._n_exponents == 2
    assert solver._n_ados == len(solver.ados.labels)
    assert solver.rhs is not None

def test_heomsolver_init_liouvillian_input_s1_3():
    H = sigmaz()
    L = QobjEvo(H)
    from qutip.core.superoperator import liouvillian
    L_sys = liouvillian(H)
    bath = _make_bosonic_bath()
    solver = HEOMSolver(L_sys, bath, max_depth=1)
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4
    assert solver.rhs is not None

def test_heomsolver_init_invalid_hamiltonian_raises_s1_4():
    bath = _make_bosonic_bath()
    with pytest.raises(TypeError, match='Hamiltonian'):
        HEOMSolver('not a qobj', bath, max_depth=1)

def test_heomsolver_init_time_dependent_hamiltonian_s1_5():
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, args: 1.0]])
    bath = _make_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    assert solver.rhs is not None
    assert isinstance(solver.rhs, QobjEvo)
    assert solver._init_rhs_time >= 0

def test_heomsolver_init_multiple_baths_s1_6():
    H = sigmaz()
    bath1 = _make_bosonic_bath()
    bath2 = _make_bosonic_bath()
    solver = HEOMSolver(H, [bath1, bath2], max_depth=1)
    assert solver._n_exponents == 4
    assert solver._n_ados == len(solver.ados.labels)
    assert solver.rhs is not None

def test_heomsolver_init_environment_api_tuple_s1_7():
    from qutip.core.environment import ExponentialBosonicEnvironment
    H = sigmaz()
    Q = sigmaz()
    env = ExponentialBosonicEnvironment(ck_real=[1.0], vk_real=[1.0], ck_imag=[0.5], vk_imag=[2.0])
    solver = HEOMSolver(H, (env, Q), max_depth=1)
    assert solver._n_exponents == 2
    assert solver.rhs is not None

def test_heomsolver_init_mismatched_dims_raises_s1_8():
    H = tensor(sigmaz(), qeye(2))
    Q1 = tensor(sigmaz(), qeye(2))
    Q2 = sigmaz()
    bath1 = BosonicBath(Q1, [1.0], [1.0], [0.5], [2.0])
    bath2 = BosonicBath(Q2, [1.0], [1.0], [0.5], [2.0])
    with pytest.raises(ValueError, match='dimensions'):
        HEOMSolver(H, [bath1, bath2], max_depth=1)

# === Segment 2 ===
import pytest
import qutip
from qutip.core import QobjEvo
from qutip.core.superoperator import liouvillian
from qutip.solver.heom.bofin_solvers import HSolverDL

def _make_system():
    H_sys = qutip.Qobj([[0.0, 1.0], [1.0, 0.0]])
    coup_op = qutip.Qobj([[1.0, 0.0], [0.0, -1.0]])
    return (H_sys, coup_op)

def test_hsolverdl_bnd_cut_approx_false_s2_1():
    """Exercise the default path (bnd_cut_approx=False) and attribute storage."""
    H_sys, coup_op = _make_system()
    solver = HSolverDL(H_sys, coup_op, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5, bnd_cut_approx=False)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False

def test_hsolverdl_bnd_cut_approx_true_hamiltonian_s2_2():
    """Exercise bnd_cut_approx=True with a Hamiltonian (oper) H_sys.

    This covers the branch where H_sys.type == 'oper' and is promoted to a
    Liouvillian, plus the terminator addition and attribute storage.
    """
    H_sys, coup_op = _make_system()
    solver = HSolverDL(H_sys, coup_op, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is True
    assert solver.L_sys.shape == (4, 4)

def test_hsolverdl_bnd_cut_approx_true_liouvillian_s2_3():
    """Exercise bnd_cut_approx=True with an already-Liouvillian H_sys.

    This covers the branch where H_sys.type != 'oper' (so no promotion is
    performed) but the terminator is still added.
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
    """Exercise the combine=False keyword argument path."""
    H_sys, coup_op = _make_system()
    solver = HSolverDL(H_sys, coup_op, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5, combine=False)
    assert solver.bnd_cut_approx is False
    assert solver.N_exp == 2

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, destroy, sigmaz, qeye, tensor
from qutip.solver.heom import HEOMSolver, BosonicBath, DrudeLorentzBath, DrudeLorentzPadeBath, heomsolve

def _make_bath():
    Q = destroy(2)
    return DrudeLorentzBath(Q, lam=0.1, gamma=0.5, T=0.1, Nk=1)

def test_heomsolve_returns_result_and_states_s3_1():
    H = sigmaz() * 0.5
    bath = _make_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, 2, rho0, tlist)
    assert result is not None
    assert len(result.times) == len(tlist)
    assert result.states is not None
    assert len(result.states) == len(tlist)
    for state in result.states:
        assert isinstance(state, Qobj)
        assert state.dims == rho0.dims

def test_heomsolve_with_e_ops_and_options_s3_2():
    H = sigmaz() * 0.5
    bath = _make_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, 2, rho0, tlist, e_ops=[sigmaz()], options={'store_states': True, 'store_ados': True})
    assert result.expect is not None
    assert len(result.expect) == 1
    assert len(result.expect[0]) == len(tlist)
    assert result.ado_states is not None
    assert len(result.ado_states) == len(tlist)

def test_heomsolve_with_list_of_baths_s3_3():
    H = sigmaz() * 0.5
    Q = destroy(2)
    bath1 = DrudeLorentzBath(Q, lam=0.1, gamma=0.5, T=0.1, Nk=1)
    bath2 = DrudeLorentzPadeBath(Q, lam=0.05, gamma=0.3, T=0.1, Nk=1)
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, [bath1, bath2], 2, rho0, tlist)
    assert result is not None
    assert len(result.times) == len(tlist)
    assert result.states is not None

def test_heomsolve_with_args_s3_4():
    H = [sigmaz(), lambda t, args: args.get('c', 0.0)]
    bath = _make_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, 2, rho0, tlist, args={'c': 0.1})
    assert result is not None
    assert len(result.times) == len(tlist)

def test_heomsolve_with_ado_state_initial_s3_5():
    H = sigmaz() * 0.5
    bath = _make_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, 2, rho0, tlist, options={'store_ados': True})
    assert result.ado_states is not None
    result2 = heomsolve(H, bath, 2, result.ado_states[-1], tlist)
    assert result2 is not None
    assert len(result2.times) == len(tlist)

def test_heomsolve_with_numpy_ado_initial_s3_6():
    H = sigmaz() * 0.5
    bath = _make_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, 2, rho0, tlist, options={'store_ados': True})
    ado_state = result.ado_states[-1]
    n_ados = len(ado_state.labels)
    arr = np.zeros((n_ados, 2, 2), dtype=complex)
    arr[0] = rho0.full()
    result2 = heomsolve(H, bath, 2, arr, tlist)
    assert result2 is not None
    assert len(result2.times) == len(tlist)

def test_heomsolve_invalid_ado_type_raises_s3_7():
    H = sigmaz() * 0.5
    bath = _make_bath()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        heomsolve(H, bath, 2, 'not-a-state', tlist)

def test_heomsolve_invalid_ado_shape_raises_s3_8():
    H = sigmaz() * 0.5
    bath = _make_bath()
    tlist = np.linspace(0, 0.1, 3)
    bad = np.zeros((1, 2, 2), dtype=complex)
    with pytest.raises(ValueError):
        heomsolve(H, bath, 2, bad, tlist)

def test_heomsolve_invalid_rho_dims_raises_s3_9():
    H = sigmaz() * 0.5
    bath = _make_bath()
    tlist = np.linspace(0, 0.1, 3)
    bad_rho = tensor(basis(2, 0), basis(2, 0)) * tensor(basis(2, 0), basis(2, 0)).dag()
    with pytest.raises(ValueError):
        heomsolve(H, bath, 2, bad_rho, tlist)

def test_heomsolve_invalid_hamiltonian_raises_s3_10():
    bath = _make_bath()
    rho0 = basis(2, 0) * basis(2, 0).dag()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        heomsolve('not-a-hamiltonian', bath, 2, rho0, tlist)

# === Segment 4 ===
import pytest
from qutip.solver.heom.bofin_solvers import HierarchyADOs

class _DummyExponent:
    """Minimal stand-in for a BathExponent used to construct HierarchyADOs."""

    def __init__(self, dim=None, vk=0.0, ck=1.0, ck2=None, sigma_bar_k_offset=None):
        self.dim = dim
        self.vk = vk
        self.ck = ck
        self.ck2 = ck2
        self.sigma_bar_k_offset = sigma_bar_k_offset

def test_hierarchy_ados_idx_method_executes_missing_line_s4_1():
    """Calling HierarchyADOs.idx directly must execute the reference body."""
    exponents = [_DummyExponent(dim=2), _DummyExponent(dim=2)]
    ados = HierarchyADOs(exponents, max_depth=2)
    label = ados.labels[0]
    result = HierarchyADOs.idx(ados, label)
    assert result == 0
    assert result == ados._label_idx[label]
    assert ados.labels[result] == label

def test_hierarchy_ados_idx_method_all_labels_s4_2():
    """Verify the reference idx method returns correct indices for all labels."""
    exponents = [_DummyExponent(dim=2), _DummyExponent(dim=2)]
    ados = HierarchyADOs(exponents, max_depth=2)
    for expected_index, label in enumerate(ados.labels):
        assert HierarchyADOs.idx(ados, label) == expected_index

def test_hierarchy_ados_idx_method_unknown_label_raises_s4_3():
    """The reference idx method should raise KeyError for unknown labels."""
    exponents = [_DummyExponent(dim=2)]
    ados = HierarchyADOs(exponents, max_depth=1)
    with pytest.raises(KeyError):
        HierarchyADOs.idx(ados, (99,))

# === Segment 5 ===
import pytest
from qutip.solver.heom.bofin_solvers import HierarchyADOs

class _FakeExponent:
    """Minimal stand-in for a BathExponent used by HierarchyADOs."""

    def __init__(self, name, dim=None):
        self.name = name
        self.dim = dim
        self.vk = 0.0
        self.ck = 1.0
        self.ck2 = None
        self.sigma_bar_k_offset = None

    def __repr__(self):
        return f'_FakeExponent({self.name!r})'

def test_exps_executes_line_229_and_returns_expected_exponents_s5_1():
    exps = [_FakeExponent('a'), _FakeExponent('b'), _FakeExponent('c')]
    ados = HierarchyADOs(exps, max_depth=3)
    result = ados.exps((1, 0, 0))
    assert result == (exps[0],)
    result = ados.exps((2, 0, 0))
    assert result == (exps[0], exps[0])
    result = ados.exps((1, 2, 1))
    assert result == (exps[0], exps[1], exps[1], exps[2])
    result = ados.exps((0, 0, 0))
    assert result == ()

def test_exps_skips_zero_entries_and_preserves_order_s5_2():
    exps = [_FakeExponent('x'), _FakeExponent('y')]
    ados = HierarchyADOs(exps, max_depth=2)
    result = ados.exps((0, 2))
    assert result == (exps[1], exps[1])
    result = ados.exps((2, 0))
    assert result == (exps[0], exps[0])
    label = (1, 2)
    assert len(ados.exps(label)) == sum(label)
