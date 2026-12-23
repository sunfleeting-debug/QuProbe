# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, basis, sigmax, sigmaz, destroy, liouvillian
from qutip.core import data as _data
from qutip.solver.heom.bofin_solvers import HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL, heomsolve
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath

def _make_bosonic_bath(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_simple_bath(Q=None):
    """A minimal BosonicBath with a single real exponential."""
    if Q is None:
        Q = sigmaz()
    return BosonicBath(Q, [0.1], [0.5], [], [])

@pytest.fixture
def simple_bath():
    return _make_simple_bath()

@pytest.fixture
def drude_bath():
    return _make_bosonic_bath()

@pytest.fixture
def heom_solver(simple_bath):
    H = sigmaz()
    return HEOMSolver(H, bath=simple_bath, max_depth=2)

def test_hierarchy_ados_labels_and_idx_s0_1_s0_1(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=2)
    assert len(ados.labels) > 0
    for i, label in enumerate(ados.labels):
        assert ados.idx(label) == i
    for label in ados.labels:
        assert sum(label) <= 2

def test_hierarchy_ados_next_prev_s0_2_s0_2(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=2)
    zero_label = (0,) * len(ados.exponents)
    nxt = ados.next(zero_label, 0)
    assert nxt is not None
    assert nxt[0] == 1
    assert ados.prev(zero_label, 0) is None
    assert ados.prev(nxt, 0) == zero_label

def test_hierarchy_ados_next_respects_max_depth_s0_3_s0_3(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=1)
    label = (1,) + (0,) * (len(ados.exponents) - 1)
    assert ados.next(label, 0) is None

def test_hierarchy_ados_exps_s0_4_s0_4(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=2)
    zero_label = (0,) * len(ados.exponents)
    assert ados.exps(zero_label) == ()
    label = (1,) + (0,) * (len(ados.exponents) - 1)
    exps = ados.exps(label)
    assert len(exps) == 1
    assert exps[0] is ados.exponents[0]

def test_hierarchy_ados_filter_level_s0_5_s0_5(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=2)
    level0 = ados.filter(level=0)
    assert level0 == [(0,) * len(ados.exponents)]
    level1 = ados.filter(level=1)
    assert all((sum(lbl) == 1 for lbl in level1))

def test_hierarchy_ados_filter_no_args_returns_all_s0_6_s0_6(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=2)
    assert ados.filter() == ados.labels

def test_hierarchy_ados_filter_mismatched_lengths_raises_s0_7_s0_7(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(tags=[None], dims=[None, None])

def test_hierarchy_ados_filter_level_mismatch_raises_s0_8_s0_8(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(level=2, tags=[None])

def test_hierarchy_ados_filter_too_many_levels_raises_s0_9_s0_9(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=1)
    with pytest.raises(ValueError):
        ados.filter(tags=[None, None])

def test_hierarchy_ados_state_extract_s0_10_s0_10(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=1)
    n = 2
    rho = Qobj(np.eye(n) / n, dims=[[n], [n]])
    ado_state = np.zeros((len(ados.labels), n, n), dtype=complex)
    ado_state[0] = np.eye(n) / n
    state = HierarchyADOsState(rho, ados, ado_state)
    extracted = state.extract(0)
    assert isinstance(extracted, Qobj)
    assert extracted.dims == rho.dims
    np.testing.assert_allclose(extracted.full(), np.eye(n) / n)

def test_hierarchy_ados_state_getattr_delegates_s0_11_s0_11(simple_bath):
    ados = HierarchyADOs(simple_bath.exponents, max_depth=1)
    n = 2
    rho = Qobj(np.eye(n) / n, dims=[[n], [n]])
    ado_state = np.zeros((len(ados.labels), n, n), dtype=complex)
    state = HierarchyADOsState(rho, ados, ado_state)
    assert state.max_depth == ados.max_depth
    assert state.labels == ados.labels

def test_heomsolver_requires_qobj_hamiltonian_s0_12_s0_12(simple_bath):
    with pytest.raises(TypeError):
        HEOMSolver('not a qobj', bath=simple_bath, max_depth=1)

def test_heomsolver_basic_construction_s0_13_s0_13(simple_bath):
    H = sigmaz()
    solver = HEOMSolver(H, bath=simple_bath, max_depth=2)
    assert solver.ados.max_depth == 2
    assert solver._n_ados == len(solver.ados.labels)
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4

def test_heomsolver_accepts_liouvillian_s0_14_s0_14(simple_bath):
    H = sigmaz()
    L = liouvillian(H)
    solver = HEOMSolver(L, bath=simple_bath, max_depth=1)
    assert solver._sys_shape == 2

def test_heomsolver_accepts_qobjevo_s0_15_s0_15(simple_bath):
    H = QobjEvo(sigmaz())
    solver = HEOMSolver(H, bath=simple_bath, max_depth=1)
    assert solver._sys_shape == 2

def test_heomsolver_multiple_baths_s0_16_s0_16():
    H = sigmaz()
    bath1 = _make_simple_bath(sigmaz())
    bath2 = _make_simple_bath(sigmax())
    solver = HEOMSolver(H, bath=[bath1, bath2], max_depth=1)
    assert solver._n_exponents == len(bath1.exponents) + len(bath2.exponents)

def test_heomsolver_mismatched_bath_dims_raises_s0_17_s0_17():
    H = sigmaz()
    bath1 = _make_simple_bath(sigmaz())
    Q_big = Qobj(np.eye(3), dims=[[3], [3]])
    bath2 = _make_simple_bath(Q_big)
    with pytest.raises(ValueError):
        HEOMSolver(H, bath=[bath1, bath2], max_depth=1)

def test_heomsolver_invalid_bath_raises_s0_18_s0_18():
    H = sigmaz()
    with pytest.raises(ValueError):
        HEOMSolver(H, bath='not a bath', max_depth=1)

def test_heomsolver_odd_parity_flag_s0_19_s0_19(simple_bath):
    H = sigmaz()
    solver = HEOMSolver(H, bath=simple_bath, max_depth=1, odd_parity=True)
    assert solver.odd_parity is True

def test_heomsolver_stats_s0_20_s0_20(simple_bath):
    H = sigmaz()
    solver = HEOMSolver(H, bath=simple_bath, max_depth=1)
    stats = solver._initialize_stats()
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'
    assert stats['max_depth'] == 1
    assert 'init ados time' in stats
    assert 'init rhs time' in stats

def test_heomsolver_prepare_state_qobj_s0_21_s0_21(heom_solver):
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    prepared = heom_solver._prepare_state(rho0)
    assert prepared.shape[0] == heom_solver._n_ados * 4

def test_heomsolver_prepare_state_wrong_dims_raises_s0_22_s0_22(heom_solver):
    rho0 = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError):
        heom_solver._prepare_state(rho0)

def test_heomsolver_prepare_state_array_s0_23_s0_23(heom_solver):
    n = heom_solver._sys_shape
    arr = np.zeros((heom_solver._n_ados, n, n), dtype=complex)
    arr[0] = np.eye(n) / n
    prepared = heom_solver._prepare_state(arr)
    assert prepared.shape[0] == heom_solver._n_ados * n * n

def test_heomsolver_prepare_state_wrong_shape_raises_s0_24_s0_24(heom_solver):
    arr = np.zeros((2, 2, 2), dtype=complex)
    with pytest.raises(ValueError):
        heom_solver._prepare_state(arr)

def test_heomsolver_prepare_state_invalid_type_raises_s0_25_s0_25(heom_solver):
    with pytest.raises(TypeError):
        heom_solver._prepare_state('invalid')

def test_heomsolver_restore_state_roundtrip_s0_26_s0_26(heom_solver):
    n = heom_solver._sys_shape
    rho0 = Qobj(np.eye(n) / n, dims=[[n], [n]])
    prepared = heom_solver._prepare_state(rho0)
    restored = heom_solver._restore_state(prepared)
    assert isinstance(restored, HierarchyADOsState)
    np.testing.assert_allclose(restored.rho.full(), rho0.full())

def test_heomsolver_run_basic_s0_27_s0_27(simple_bath):
    H = sigmaz()
    solver = HEOMSolver(H, bath=simple_bath, max_depth=1)
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 1, 5)
    result = solver.run(rho0, tlist)
    assert len(result.states) == len(tlist)
    assert result.states[0].dims == rho0.dims

def test_heomsolver_run_with_e_ops_s0_28_s0_28(simple_bath):
    H = sigmaz()
    solver = HEOMSolver(H, bath=simple_bath, max_depth=1)
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 1, 5)
    result = solver.run(rho0, tlist, e_ops=[sigmaz()])
    assert len(result.expect) == 1
    assert len(result.expect[0]) == len(tlist)

def test_heomsolver_run_store_ados_s0_29_s0_29(simple_bath):
    H = sigmaz()
    solver = HEOMSolver(H, bath=simple_bath, max_depth=1, options={'store_ados': True})
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 1, 3)
    result = solver.run(rho0, tlist)
    assert len(result.ado_states) == len(tlist)
    assert result.final_ado_state is not None

def test_heomsolve_basic_s0_30_s0_30(simple_bath):
    H = sigmaz()
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 1, 5)
    result = heomsolve(H, simple_bath, 1, rho0, tlist)
    assert len(result.states) == len(tlist)

def test_heomsolve_with_e_ops_s0_31_s0_31(simple_bath):
    H = sigmaz()
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 1, 5)
    result = heomsolve(H, simple_bath, 1, rho0, tlist, e_ops=[sigmaz()])
    assert len(result.expect) == 1

def test_heomsolver_steady_state_time_dependent_raises_s0_32_s0_32(simple_bath):
    H = QobjEvo([sigmaz(), [sigmax(), lambda t: t]])
    solver = HEOMSolver(H, bath=simple_bath, max_depth=1)
    with pytest.raises(ValueError):
        solver.steady_state(use_mkl=False)

def test_hsolver_dl_basic_s0_33_s0_33():
    H = sigmaz()
    solver = HSolverDL(H, sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5)
    assert isinstance(solver, HEOMSolver)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False

def test_hsolver_dl_bnd_cut_approx_s0_34_s0_34():
    H = sigmaz()
    solver = HSolverDL(H, sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True

def test_hsolver_dl_run_s0_35_s0_35():
    H = sigmaz()
    solver = HSolverDL(H, sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5)
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 1, 3)
    result = solver.run(rho0, tlist)
    assert len(result.states) == len(tlist)
import numpy as np
import pytest
from scipy import sparse
from qutip import Qobj, QobjEvo, basis, sigmax, sigmaz, qeye, tensor
from qutip.core import data as _data
from qutip.core.environment import BosonicEnvironment, FermionicEnvironment, ExponentialBosonicEnvironment, ExponentialFermionicEnvironment
from qutip.solver.heom.bofin_baths import Bath, BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath
from qutip.solver.heom.bofin_solvers import HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL, heomsolve, _GatherHEOMRHS

def _make_bosonic_bath_s1(Nk=1, T=1.0, lam=0.1, gamma=0.5, Q=None):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_fermionic_bath():
    Q = sigmaz()
    exp = BathExponent('+', 1.0, 0.5, Q=Q, sigma_bar_k_offset=1)
    exp2 = BathExponent('-', 1.0, 0.5, Q=Q, sigma_bar_k_offset=-1)
    return FermionicBath(Q, [exp, exp2])

def _make_result(store_ados=False):
    options = {'store_ados': store_ados}
    result = HEOMResult.__new__(HEOMResult)
    result.options = options
    result.store_ados = store_ados
    result._final_ado_state = None
    result.ado_states = []
    return result

def test_hierarchy_ados_next_prev_boundaries_s1_1_s0_36():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    label = (0,) * len(ados.exponents)
    for k in range(len(ados.exponents)):
        assert ados.prev(label, k) is None
    deep = tuple([ados.max_depth] + [0] * (len(ados.exponents) - 1))
    if deep in ados._label_idx:
        for k in range(len(ados.exponents)):
            assert ados.next(deep, k) is None

def test_hierarchy_ados_next_respects_dim_limit_s1_2_s0_37():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=5)
    for k, dim in enumerate(ados.dims):
        if dim == 1:
            label = (0,) * len(ados.exponents)
            assert ados.next(label, k) is None

def test_hierarchy_ados_exps_empty_label_s1_3_s0_38():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    label = (0,) * len(ados.exponents)
    assert ados.exps(label) == ()

def test_hierarchy_ados_filter_mismatched_lengths_s1_4_s0_39():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError, match='same length'):
        ados.filter(tags=[1, 2], dims=[1])

def test_hierarchy_ados_filter_too_many_levels_s1_5_s0_40():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    with pytest.raises(ValueError, match='maximum depth'):
        ados.filter(tags=[1, 2, 3])

def test_hierarchy_ados_filter_level_mismatch_s1_6_s0_41():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError, match='level parameter'):
        ados.filter(level=1, tags=[1, 2])

def test_hierarchy_ados_filter_no_filters_returns_all_s1_7_s0_42():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    assert ados.filter() == ados.labels

def test_hierarchy_ados_filter_by_level_only_s1_8_s0_43():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    level0 = ados.filter(level=0)
    assert all((sum(lbl) == 0 for lbl in level0))

def test_hierarchy_ados_filter_types_string_conversion_s1_9_s0_44():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    result = ados.filter(types=['R'])
    assert isinstance(result, list)

def test_hierarchy_ados_state_getattr_delegation_s1_10_s0_45():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    rho = Qobj(np.eye(n) / n, dims=[[n], [n]])
    ado_state = np.zeros((len(ados.labels), n, n), dtype=complex)
    state = HierarchyADOsState(rho, ados, ado_state)
    assert state.max_depth == ados.max_depth
    assert state.dims == ados.dims

def test_hierarchy_ados_state_extract_by_int_and_label_s1_11_s0_46():
    bath = _make_bosonic_bath_s1(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    rho = Qobj(np.eye(n) / n, dims=[[n], [n]])
    ado_state = np.zeros((len(ados.labels), n, n), dtype=complex)
    ado_state[0] = np.eye(n)
    state = HierarchyADOsState(rho, ados, ado_state)
    q_int = state.extract(0)
    q_lbl = state.extract(ados.labels[0])
    assert q_int.dims == rho.dims
    assert np.allclose(q_int.full(), q_lbl.full())

def test_heom_result_e_op_func_unsupported_type_s1_12_s0_47():
    result = _make_result()
    with pytest.raises(TypeError, match='unsupported type'):
        result._e_op_func('not an operator')

def test_heom_result_e_op_func_qobj_s1_13_s0_48():
    result = _make_result()
    op = qeye(2)
    fn = result._e_op_func(op)
    assert callable(fn)

def test_heom_result_e_op_func_qobjevo_s1_14_s0_49():
    result = _make_result()
    op = QobjEvo(qeye(2))
    fn = result._e_op_func(op)
    assert callable(fn)

def test_heom_result_e_op_func_callable_s1_15_s0_50():
    result = _make_result()
    fn = result._e_op_func(lambda t, s: 0.0)
    assert fn(0, None) == 0.0

def test_heom_result_final_ado_state_none_when_empty_s1_16_s0_51():
    result = _make_result(store_ados=True)
    assert result.final_ado_state is None

def test_heom_result_final_ado_state_returns_last_s1_17_s0_52():
    result = _make_result(store_ados=True)
    result.ado_states = ['a', 'b', 'c']
    assert result.final_ado_state == 'c'

def test_heom_result_final_ado_state_prefers_final_s1_18_s0_53():
    result = _make_result(store_ados=True)
    result.ado_states = ['a', 'b']
    result._final_ado_state = 'final'
    assert result.final_ado_state == 'final'

def test_heomsolver_invalid_hamiltonian_type_s1_19_s0_54():
    bath = _make_bosonic_bath_s1(Nk=1)
    with pytest.raises(TypeError, match='Qobj or QobjEvo'):
        HEOMSolver('not a hamiltonian', bath=bath, max_depth=1)

def test_heomsolver_invalid_bath_spec_s1_20_s0_55():
    H = sigmaz()
    with pytest.raises(ValueError, match='Environments must be passed'):
        HEOMSolver(H, bath='not a bath', max_depth=1)

def test_heomsolver_mismatched_coupling_dims_s1_21_s0_56():
    Q1 = sigmaz()
    Q2 = tensor(sigmaz(), qeye(2))
    bath1 = DrudeLorentzBath(Q=Q1, lam=0.1, gamma=0.5, Nk=1, T=1.0)
    bath2 = DrudeLorentzBath(Q=Q2, lam=0.1, gamma=0.5, Nk=1, T=1.0)
    H = tensor(sigmaz(), qeye(2))
    with pytest.raises(ValueError, match='same dimensions'):
        HEOMSolver(H, bath=[bath1, bath2], max_depth=1)

def test_heomsolver_odd_parity_flag_s1_22_s0_57():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1, odd_parity=True)
    assert solver.odd_parity is True

def test_heomsolver_odd_parity_default_false_s1_23_s0_58():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    assert solver.odd_parity is False

def test_heomsolver_accepts_liouvillian_s1_24_s0_59():
    bath = _make_bosonic_bath_s1(Nk=1)
    from qutip.core.superoperator import liouvillian
    L = liouvillian(sigmaz())
    solver = HEOMSolver(L, bath=bath, max_depth=1)
    assert solver._sys_shape == 2

def test_heomsolver_accepts_qobjevo_s1_25_s0_60():
    bath = _make_bosonic_bath_s1(Nk=1)
    H = QobjEvo(sigmaz())
    solver = HEOMSolver(H, bath=bath, max_depth=1)
    assert solver._sys_shape == 2

def test_heomsolver_is_environment_api_short_tuple_s1_26_s0_61():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    assert solver._is_environment_api((sigmaz(),)) is False

def test_heomsolver_is_environment_api_non_env_s1_27_s0_62():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    assert solver._is_environment_api(('not env', sigmaz())) is False

def test_heomsolver_steady_state_time_dependent_raises_s1_28_s0_63():
    bath = _make_bosonic_bath_s1(Nk=1)
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, args: t]])
    solver = HEOMSolver(H, bath=bath, max_depth=1)
    with pytest.raises(ValueError, match='time-dependent'):
        solver.steady_state()

def test_heomsolver_steady_state_returns_tuple_s1_29_s0_64():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    rho_ss, ado_ss = solver.steady_state(use_mkl=False)
    assert isinstance(rho_ss, Qobj)
    assert isinstance(ado_ss, HierarchyADOsState)
    assert rho_ss.dims == [[2], [2]]

def test_prepare_state_invalid_type_s1_30_s0_65():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    with pytest.raises(TypeError, match='Initial ADOs passed'):
        solver._prepare_state('not a state')

def test_prepare_state_wrong_ado_shape_s1_31_s0_66():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    bad = np.zeros((3, 3, 3), dtype=complex)
    with pytest.raises(ValueError, match='hierarchy shape'):
        solver._prepare_state(bad)

def test_prepare_state_wrong_rho_dims_s1_32_s0_67():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    rho = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError, match='system dims'):
        solver._prepare_state(rho)

def test_prepare_state_from_hierarchy_ados_state_s1_33_s0_68():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    n = solver._sys_shape
    rho = Qobj(np.eye(n) / n, dims=[[n], [n]])
    ado_state = np.zeros((solver._n_ados, n, n), dtype=complex)
    ado_state[0] = np.eye(n)
    has = HierarchyADOsState(rho, solver.ados, ado_state)
    prepared = solver._prepare_state(has)
    assert prepared.shape[0] == n ** 2 * solver._n_ados

def test_prepare_state_from_qobj_s1_34_s0_69():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    rho = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    prepared = solver._prepare_state(rho)
    assert prepared.shape[0] == 4 * solver._n_ados

def test_restore_state_roundtrip_s1_35_s0_70():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    n = solver._sys_shape
    rho = Qobj(np.eye(n) / n, dims=[[n], [n]])
    prepared = solver._prepare_state(rho)
    restored = solver._restore_state(prepared)
    assert isinstance(restored, HierarchyADOsState)
    assert restored.rho.dims == rho.dims

def test_initialize_stats_contains_expected_keys_s1_36_s0_71():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    stats = solver._initialize_stats()
    for key in ('init ados time', 'init superop cache time', 'init rhs time', 'solver', 'max_depth'):
        assert key in stats
    assert stats['max_depth'] == 1
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'

def test_hsolverdl_basic_construction_s1_37_s0_72():
    solver = HSolverDL(sigmaz(), sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False

def test_hsolverdl_bnd_cut_approx_s1_38_s0_73():
    solver = HSolverDL(sigmaz(), sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True

def test_hsolverdl_combine_false_s1_39_s0_74():
    solver = HSolverDL(sigmaz(), sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5, combine=False)
    assert solver.N_exp == 2

def test_gather_heom_rhs_empty_s1_40_s0_75():
    f_idx = {(): 0}
    gather = _GatherHEOMRHS(f_idx, block=4, nhe=1)
    result = gather.gather()
    assert result.shape == (4, 4)

def test_heomsolve_basic_s1_41_s0_76():
    bath = _make_bosonic_bath_s1(Nk=1)
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(sigmaz(), bath, max_depth=1, state0=rho0, tlist=tlist)
    assert len(result.states) == 3

def test_heomsolve_with_e_ops_s1_42_s0_77():
    bath = _make_bosonic_bath_s1(Nk=1)
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(sigmaz(), bath, max_depth=1, state0=rho0, tlist=tlist, e_ops=[sigmaz()])
    assert len(result.expect) == 1

def test_grad_prev_bosonic_unsupported_type_s1_43_s0_78():
    bath = _make_bosonic_bath_s1(Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    for k, exp in enumerate(solver.ados.exponents):
        if not exp.fermionic:
            original = exp.type
            try:
                exp.type = 'INVALID'
                he_n = tuple([1] + [0] * (len(solver.ados.exponents) - 1))
                with pytest.raises(ValueError, match='Unsupported type'):
                    solver._grad_prev_bosonic(he_n, k)
            finally:
                exp.type = original
            return
    pytest.skip('No bosonic exponent found')

# === Segment 1 ===
import pytest
from qutip.solver.heom.bofin_solvers import HierarchyADOs

def test_idx_missing_label_raises_keyerror_s1_1():

    class _Dummy:

        def __init__(self):
            self._label_idx = {(): 0, (1,): 1}
        idx = HierarchyADOs.idx
    dummy = _Dummy()
    assert dummy.idx(()) == 0
    assert dummy.idx((1,)) == 1
    with pytest.raises(KeyError):
        dummy.idx((2,))
