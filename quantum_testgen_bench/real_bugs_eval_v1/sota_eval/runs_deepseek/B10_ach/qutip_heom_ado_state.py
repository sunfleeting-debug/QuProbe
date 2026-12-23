# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, basis, sigmax, sigmaz, destroy, identity
from qutip.core.superoperator import liouvillian
from qutip.solver.heom.bofin_solvers import HEOMSolver, HEOMResult, HierarchyADOs, HierarchyADOsState, HSolverDL, heomsolve
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath

def _simple_bosonic_bath(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _simple_hamiltonian():
    return 0.5 * sigmaz()

def _simple_initial_state():
    return basis(2, 0).proj()

def test_hierarchy_ados_basic_construction_s0_1_s0_1():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    assert ados.max_depth == 2
    assert len(ados.labels) > 0
    assert ados.labels[0] == tuple((0 for _ in ados.exponents))
    assert ados.idx(ados.labels[0]) == 0

def test_hierarchy_ados_idx_roundtrip_s0_2_s0_2():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    for i, label in enumerate(ados.labels):
        assert ados.idx(label) == i

def test_hierarchy_ados_next_and_prev_s0_3_s0_3():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = tuple((0 for _ in ados.exponents))
    nxt = ados.next(zero, 0)
    assert nxt is not None
    assert nxt[0] == 1
    assert ados.prev(nxt, 0) == zero
    assert ados.prev(zero, 0) is None

def test_hierarchy_ados_next_respects_max_depth_s0_4_s0_4():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    zero = tuple((0 for _ in ados.exponents))
    nxt = ados.next(zero, 0)
    assert nxt is not None
    assert ados.next(nxt, 0) is None

def test_hierarchy_ados_exps_s0_5_s0_5():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = tuple((0 for _ in ados.exponents))
    assert ados.exps(zero) == ()
    nxt = ados.next(zero, 0)
    exps = ados.exps(nxt)
    assert len(exps) == 1
    assert exps[0] is ados.exponents[0]

def test_hierarchy_ados_filter_level_s0_6_s0_6():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    level0 = ados.filter(level=0)
    assert level0 == [tuple((0 for _ in ados.exponents))]
    level1 = ados.filter(level=1)
    assert all((sum(lbl) == 1 for lbl in level1))

def test_hierarchy_ados_filter_no_args_returns_all_s0_7_s0_7():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    assert ados.filter() == ados.labels

def test_hierarchy_ados_filter_mismatched_lengths_raises_s0_8_s0_8():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(tags=[None, None], dims=[None])

def test_hierarchy_ados_filter_level_mismatch_raises_s0_9_s0_9():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(level=1, tags=[None, None])

def test_hierarchy_ados_filter_too_many_levels_raises_s0_10_s0_10():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    with pytest.raises(ValueError):
        ados.filter(tags=[None, None])

def test_hierarchy_ados_state_extract_by_index_and_label_s0_11_s0_11():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    n_ados = len(ados.labels)
    rho = basis(2, 0).proj()
    ado_state = np.zeros((n_ados, n, n), dtype=complex)
    ado_state[0] = rho.full()
    state = HierarchyADOsState(rho, ados, ado_state)
    extracted = state.extract(0)
    assert isinstance(extracted, Qobj)
    assert extracted.dims == rho.dims
    np.testing.assert_allclose(extracted.full(), rho.full())
    label0 = ados.labels[0]
    extracted2 = state.extract(label0)
    np.testing.assert_allclose(extracted2.full(), rho.full())

def test_hierarchy_ados_state_getattr_delegates_s0_12_s0_12():
    bath = _simple_bosonic_bath()
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    n_ados = len(ados.labels)
    rho = basis(2, 0).proj()
    ado_state = np.zeros((n_ados, n, n), dtype=complex)
    state = HierarchyADOsState(rho, ados, ado_state)
    assert state.max_depth == ados.max_depth
    assert state.labels == ados.labels

def test_heomsolver_construction_basic_s0_13_s0_13():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=2)
    assert solver.ados.max_depth == 2
    assert solver._n_ados == len(solver.ados.labels)
    assert solver._sys_shape == 2

def test_heomsolver_construction_accepts_qobjevo_s0_14_s0_14():
    H = QobjEvo(_simple_hamiltonian())
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    assert solver._sys_shape == 2

def test_heomsolver_construction_accepts_liouvillian_s0_15_s0_15():
    H = _simple_hamiltonian()
    L = liouvillian(H)
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(L, bath, max_depth=1)
    assert solver._sys_shape == 2

def test_heomsolver_construction_invalid_H_raises_s0_16_s0_16():
    bath = _simple_bosonic_bath()
    with pytest.raises(TypeError):
        HEOMSolver('not a qobj', bath, max_depth=1)

def test_heomsolver_construction_multiple_baths_s0_17_s0_17():
    H = _simple_hamiltonian()
    bath1 = _simple_bosonic_bath(Q=sigmaz())
    bath2 = _simple_bosonic_bath(Q=sigmax())
    solver = HEOMSolver(H, [bath1, bath2], max_depth=1)
    assert solver._n_exponents == len(bath1.exponents) + len(bath2.exponents)

def test_heomsolver_construction_mismatched_dims_raises_s0_18_s0_18():
    H = _simple_hamiltonian()
    bath1 = _simple_bosonic_bath(Q=sigmaz())
    Q_big = Qobj(np.eye(3))
    bath2 = _simple_bosonic_bath(Q=Q_big)
    with pytest.raises(ValueError):
        HEOMSolver(H, [bath1, bath2], max_depth=1)

def test_heomsolver_construction_invalid_bath_raises_s0_19_s0_19():
    H = _simple_hamiltonian()
    with pytest.raises(ValueError):
        HEOMSolver(H, 'not a bath', max_depth=1)

def test_heomsolver_odd_parity_flag_s0_20_s0_20():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1, odd_parity=True)
    assert solver.odd_parity is True

def test_heomsolver_options_defaults_s0_21_s0_21():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    assert solver.options['store_ados'] is False
    assert solver.options['method'] == 'adams'

def test_heomsolver_run_returns_result_s0_22_s0_22():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    result = solver.run(rho0, tlist)
    assert isinstance(result, HEOMResult)
    assert len(result.states) == len(tlist)
    assert result.states[0].dims == rho0.dims

def test_heomsolver_run_with_e_ops_s0_23_s0_23():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    result = solver.run(rho0, tlist, e_ops=[sigmaz()])
    assert len(result.expect) == 1
    assert len(result.expect[0]) == len(tlist)

def test_heomsolver_run_store_ados_s0_24_s0_24():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1, options={'store_ados': True})
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    result = solver.run(rho0, tlist)
    assert len(result.ado_states) == len(tlist)
    assert isinstance(result.ado_states[0], HierarchyADOsState)

def test_heomsolver_run_initial_ado_state_s0_25_s0_25():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    n = solver._sys_shape
    n_ados = solver._n_ados
    rho0 = _simple_initial_state()
    ado_init = np.zeros((n_ados, n, n), dtype=complex)
    ado_init[0] = rho0.full()
    tlist = np.linspace(0, 0.1, 3)
    result = solver.run(ado_init, tlist)
    assert len(result.states) == len(tlist)

def test_heomsolver_run_invalid_initial_state_dims_raises_s0_26_s0_26():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    rho0 = Qobj(np.eye(3))
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(ValueError):
        solver.run(rho0, tlist)

def test_heomsolver_run_invalid_ado_shape_raises_s0_27_s0_27():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    bad = np.zeros((2, 2, 2), dtype=complex)
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(ValueError):
        solver.run(bad, tlist)

def test_heomsolver_run_invalid_ado_type_raises_s0_28_s0_28():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        solver.run('not a state', tlist)

def test_heomsolver_steady_state_time_dependent_raises_s0_29_s0_29():
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, args: t]])
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    with pytest.raises(ValueError):
        solver.steady_state(use_mkl=False)

def test_heomsolve_basic_s0_30_s0_30():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, max_depth=1, state0=rho0, tlist=tlist)
    assert isinstance(result, HEOMResult)
    assert len(result.states) == len(tlist)

def test_heomsolve_with_e_ops_s0_31_s0_31():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(H, bath, max_depth=1, state0=rho0, tlist=tlist, e_ops=[sigmaz()])
    assert len(result.expect) == 1

def test_hsolver_dl_construction_s0_32_s0_32():
    H = _simple_hamiltonian()
    solver = HSolverDL(H_sys=H, coup_op=sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5)
    assert isinstance(solver, HEOMSolver)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False

def test_hsolver_dl_bnd_cut_approx_s0_33_s0_33():
    H = _simple_hamiltonian()
    solver = HSolverDL(H_sys=H, coup_op=sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True

def test_hsolver_dl_run_s0_34_s0_34():
    H = _simple_hamiltonian()
    solver = HSolverDL(H_sys=H, coup_op=sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5)
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    result = solver.run(rho0, tlist)
    assert isinstance(result, HEOMResult)
    assert len(result.states) == len(tlist)

def test_heom_result_final_ado_state_none_when_not_stored_s0_35_s0_35():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    result = solver.run(rho0, tlist)
    assert result.final_ado_state is None

def test_heom_result_final_ado_state_when_stored_s0_36_s0_36():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1, options={'store_ados': True, 'store_final_state': True})
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    result = solver.run(rho0, tlist)
    assert result.final_ado_state is not None
    assert isinstance(result.final_ado_state, HierarchyADOsState)

def test_heom_result_e_op_func_qobj_s0_37_s0_37():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    result = solver.run(rho0, tlist, e_ops=[sigmaz()])
    assert np.isclose(result.expect[0][0], 1.0, atol=1e-06)

def test_heom_result_e_op_func_callable_s0_38_s0_38():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)

    def my_e_op(t, ado_state):
        return ado_state.rho.tr().real
    result = solver.run(rho0, tlist, e_ops=[my_e_op])
    assert len(result.expect) == 1
    assert np.isclose(result.expect[0][0], 1.0, atol=1e-06)

def test_heom_result_e_op_func_invalid_type_raises_s0_39_s0_39():
    H = _simple_hamiltonian()
    bath = _simple_bosonic_bath()
    solver = HEOMSolver(H, bath, max_depth=1)
    rho0 = _simple_initial_state()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        solver.run(rho0, tlist, e_ops=[12345])
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, basis, sigmax, sigmaz, destroy, liouvillian
from qutip.core import data as _data
from qutip.solver.heom.bofin_solvers import HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL, heomsolve, _GatherHEOMRHS
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath(Nk=1, T=1.0, lam=0.1, gamma=0.5, Q=None):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_fermionic_bath():
    """Create a simple fermionic bath with a single exponential."""
    Q = destroy(2)
    exp = BathExponent('+', 1.0, 0.5, Q=Q, sigma_bar_k_offset=1)
    exp2 = BathExponent('-', 1.0, 0.5, Q=Q, sigma_bar_k_offset=-1)
    return FermionicBath([exp, exp2])

def _make_result(store_ados=False):
    return HEOMResult([], {'store_ados': store_ados, 'store_states': False, 'store_final_state': False, 'normalize_output': False})

def test_hierarchy_ados_next_prev_boundaries_s1_1_s0_40():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    label = (0,) * len(ados.exponents)
    deep = (2,) + (0,) * (len(ados.exponents) - 1)
    assert ados.next(deep, 0) is None
    assert ados.prev(label, 0) is None
    nxt = ados.next(label, 0)
    assert nxt is not None and nxt[0] == 1
    assert ados.prev(nxt, 0) == label

def test_hierarchy_ados_next_respects_dim_limit_s1_2_s0_41():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=5)
    label = tuple((ados.dims[k] - 1 for k in range(len(ados.dims))))
    assert ados.next(label, 0) is None

def test_hierarchy_ados_exps_empty_label_s1_3_s0_42():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    label = (0,) * len(ados.exponents)
    assert ados.exps(label) == ()

def test_hierarchy_ados_filter_mismatched_lengths_s1_4_s0_43():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError, match='same length'):
        ados.filter(tags=[1, 2], dims=[1])

def test_hierarchy_ados_filter_too_many_levels_s1_5_s0_44():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    with pytest.raises(ValueError, match='maximum depth'):
        ados.filter(tags=[1, 2, 3])

def test_hierarchy_ados_filter_level_mismatch_s1_6_s0_45():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError, match='level parameter'):
        ados.filter(level=1, tags=[1, 2])

def test_hierarchy_ados_filter_no_filters_returns_all_s1_7_s0_46():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    result = ados.filter()
    assert result == ados.labels

def test_hierarchy_ados_filter_by_level_only_s1_8_s0_47():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    result = ados.filter(level=0)
    assert all((sum(lbl) == 0 for lbl in result))

def test_hierarchy_ados_filter_invalid_type_string_s1_9_s0_48():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(KeyError):
        ados.filter(types=['not_a_type'])

def test_hierarchy_ados_state_extract_by_index_and_label_s1_10_s0_49():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    rho = Qobj(np.eye(n) / n, dims=[[2], [2]])
    ado_state = np.zeros((len(ados.labels), n, n), dtype=complex)
    ado_state[0] = np.eye(n) / n
    state = HierarchyADOsState(rho, ados, ado_state)
    extracted_idx = state.extract(0)
    extracted_lbl = state.extract(ados.labels[0])
    assert extracted_idx.dims == rho.dims
    assert np.allclose(extracted_idx.full(), extracted_lbl.full())

def test_hierarchy_ados_state_getattr_delegates_s1_11_s0_50():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    rho = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    ado_state = np.zeros((len(ados.labels), 2, 2), dtype=complex)
    state = HierarchyADOsState(rho, ados, ado_state)
    assert state.max_depth == ados.max_depth
    assert state.labels == ados.labels

def test_heom_result_e_op_func_invalid_type_s1_12_s0_51():
    result = _make_result()
    with pytest.raises(TypeError, match='unsupported type'):
        result._e_op_func('not_an_op')

def test_heom_result_e_op_func_qobj_s1_13_s0_52():
    result = _make_result()
    op = sigmaz()
    func = result._e_op_func(op)
    assert callable(func)

def test_heom_result_e_op_func_callable_s1_14_s0_53():
    result = _make_result()
    func = result._e_op_func(lambda t, s: 1.0)
    assert func(0, None) == 1.0

def test_heom_result_final_ado_state_none_when_empty_s1_15_s0_54():
    result = _make_result()
    assert result.final_ado_state is None

def test_heomsolver_invalid_hamiltonian_type_s1_16_s0_55():
    bath = _make_bosonic_bath(Nk=1)
    with pytest.raises(TypeError, match='Qobj or QobjEvo'):
        HEOMSolver('not_a_hamiltonian', bath=bath, max_depth=1)

def test_heomsolver_invalid_bath_spec_s1_17_s0_56():
    H = sigmaz()
    with pytest.raises(ValueError, match='Environments must be passed'):
        HEOMSolver(H, bath='not_a_bath', max_depth=1)

def test_heomsolver_mismatched_coupling_dims_s1_18_s0_57():
    Q1 = sigmaz()
    Q2 = destroy(3)
    bath1 = DrudeLorentzBath(Q=Q1, lam=0.1, gamma=0.5, Nk=0, T=1.0)
    bath2 = DrudeLorentzBath(Q=Q2, lam=0.1, gamma=0.5, Nk=0, T=1.0)
    with pytest.raises(ValueError, match='same dimensions'):
        HEOMSolver(sigmaz(), bath=[bath1, bath2], max_depth=1)

def test_heomsolver_odd_parity_flag_s1_19_s0_58():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1, odd_parity=True)
    assert solver.odd_parity is True

def test_heomsolver_odd_parity_default_false_s1_20_s0_59():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    assert solver.odd_parity is False

def test_heomsolver_accepts_liouvillian_s1_21_s0_60():
    bath = _make_bosonic_bath(Nk=0)
    L = liouvillian(sigmaz())
    solver = HEOMSolver(L, bath=bath, max_depth=1)
    assert solver._sys_shape == 2

def test_heomsolver_accepts_qobjevo_s1_22_s0_61():
    bath = _make_bosonic_bath(Nk=0)
    H = QobjEvo(sigmaz())
    solver = HEOMSolver(H, bath=bath, max_depth=1)
    assert solver._sys_shape == 2

def test_prepare_state_invalid_ado_type_s1_23_s0_62():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    with pytest.raises(TypeError, match='Initial ADOs passed'):
        solver._prepare_state('not_a_state')

def test_prepare_state_wrong_ado_shape_s1_24_s0_63():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    bad = np.zeros((3, 3, 3), dtype=complex)
    with pytest.raises(ValueError, match='hierarchy shape'):
        solver._prepare_state(bad)

def test_prepare_state_wrong_rho_dims_s1_25_s0_64():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    rho = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError, match='system dims'):
        solver._prepare_state(rho)

def test_prepare_state_valid_qobj_s1_26_s0_65():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    rho = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    prepared = solver._prepare_state(rho)
    assert prepared.shape[0] == 4 * solver._n_ados

def test_prepare_state_valid_ado_array_s1_27_s0_66():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    n = solver._sys_shape
    arr = np.zeros((solver._n_ados, n, n), dtype=complex)
    arr[0] = np.eye(n) / n
    prepared = solver._prepare_state(arr)
    assert prepared.shape[0] == n * n * solver._n_ados

def test_steady_state_time_dependent_raises_s1_28_s0_67():
    bath = _make_bosonic_bath(Nk=0)
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, args: t]])
    solver = HEOMSolver(H, bath=bath, max_depth=1)
    with pytest.raises(ValueError, match='time-dependent'):
        solver.steady_state()

def test_restore_state_roundtrip_s1_29_s0_68():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    n = solver._sys_shape
    rho = Qobj(np.eye(n) / n, dims=solver._sys_dims)
    prepared = solver._prepare_state(rho)
    restored = solver._restore_state(prepared)
    assert isinstance(restored, HierarchyADOsState)
    assert np.allclose(restored.rho.full(), rho.full())

def test_hsolverdl_basic_construction_s1_30_s0_69():
    solver = HSolverDL(sigmaz(), sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=1, cut_freq=0.5)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 1
    assert solver.bnd_cut_approx is False

def test_hsolverdl_bnd_cut_approx_s1_31_s0_70():
    solver = HSolverDL(sigmaz(), sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=1, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True

def test_hsolverdl_combine_false_s1_32_s0_71():
    solver = HSolverDL(sigmaz(), sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=1, cut_freq=0.5, combine=False)
    assert solver.N_exp == 1

def test_gather_heom_rhs_empty_s1_33_s0_72():
    f_idx = {(): 0}
    gather = _GatherHEOMRHS(f_idx, block=4, nhe=1)
    result = gather.gather()
    assert result.shape == (4, 4)

def test_heomsolve_basic_s1_34_s0_73():
    bath = _make_bosonic_bath(Nk=0)
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(sigmaz(), bath, max_depth=1, state0=rho0, tlist=tlist)
    assert len(result.states) == 3

def test_heomsolve_with_e_ops_s1_35_s0_74():
    bath = _make_bosonic_bath(Nk=0)
    rho0 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 3)
    result = heomsolve(sigmaz(), bath, max_depth=1, state0=rho0, tlist=tlist, e_ops=[sigmaz()])
    assert len(result.expect) == 1

def test_heomsolver_store_ados_option_s1_36_s0_75():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1, options={'store_ados': True})
    assert solver.options['store_ados'] is True

def test_heomsolver_state_data_type_option_s1_37_s0_76():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1, options={'state_data_type': 'csr'})
    assert solver.options['state_data_type'] == 'csr'

def test_heomsolver_initialize_stats_s1_38_s0_77():
    bath = _make_bosonic_bath(Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    stats = solver._initialize_stats()
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'
    assert stats['max_depth'] == 1
    assert 'init ados time' in stats
    assert 'init superop cache time' in stats
    assert 'init rhs time' in stats

# === Segment 1 ===
import pytest
from qutip.solver.heom.bofin_solvers import HierarchyADOs

def test_hierarchy_ados_idx_missing_label_raises_keyerror_s1_1():
    ados = HierarchyADOs.__new__(HierarchyADOs)
    ados._label_idx = {(): 0, (0,): 1}
    assert ados.idx(()) == 0
    assert ados.idx((0,)) == 1
    with pytest.raises(KeyError):
        ados.idx((1, 2, 3))
