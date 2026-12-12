# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath(Q=None, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver(max_depth=2, Nk=1):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath(Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_hierarchy_ados_labels_and_idx_s0_1():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    assert all((isinstance(lbl, tuple) for lbl in ados.labels))
    assert all((sum(lbl) <= 2 for lbl in ados.labels))
    for i, lbl in enumerate(ados.labels):
        assert ados.idx(lbl) == i
    assert ados.labels[0] == tuple((0 for _ in ados.dims))

def test_hierarchy_ados_next_prev_s0_2():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = tuple((0 for _ in ados.dims))
    nxt = ados.next(zero, 0)
    assert nxt is not None
    assert nxt[0] == 1
    assert sum(nxt) == 1
    assert ados.prev(zero, 0) is None
    deep = tuple((ados.dims[0] - 1 if i == 0 else 0 for i in range(len(ados.dims))))
    max_lbl = tuple((0 for _ in ados.dims))
    max_lbl = (min(ados.max_depth, ados.dims[0] - 1),) + max_lbl[1:]
    assert ados.next(max_lbl, 0) is None

def test_hierarchy_ados_exps_s0_3():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = tuple((0 for _ in ados.dims))
    assert ados.exps(zero) == ()
    one = ados.next(zero, 0)
    exps = ados.exps(one)
    assert len(exps) == 1
    assert exps[0] is ados.exponents[0]

def test_hierarchy_ados_filter_level_s0_4():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    lvl0 = ados.filter(level=0)
    assert lvl0 == [tuple((0 for _ in ados.dims))]
    lvl1 = ados.filter(level=1)
    assert all((sum(lbl) == 1 for lbl in lvl1))
    assert len(lvl1) == len(ados.dims)

def test_hierarchy_ados_filter_errors_s0_5():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(tags=[1, 2], dims=[1])
    with pytest.raises(ValueError):
        ados.filter(level=1, tags=[1, 2, 3])
    with pytest.raises(ValueError):
        ados.filter(level=1, tags=[1, 2])

def test_hierarchy_ados_state_extract_s0_6():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    n_ados = len(ados.labels)
    rho = qutip.ket2dm(qutip.basis(2, 0))
    ado_state = np.zeros((n_ados, n, n), dtype=complex)
    ado_state[0] = rho.full()
    state = HierarchyADOsState(rho, ados, ado_state)
    extracted = state.extract(0)
    assert isinstance(extracted, Qobj)
    assert extracted.dims == rho.dims
    np.testing.assert_allclose(extracted.full(), rho.full(), atol=1e-12)
    zero_label = tuple((0 for _ in ados.dims))
    extracted2 = state.extract(zero_label)
    np.testing.assert_allclose(extracted2.full(), rho.full(), atol=1e-12)
    assert state.max_depth == ados.max_depth

def test_heomsolver_construction_s0_7():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    assert solver.ados.max_depth == 2
    assert solver._n_ados == len(solver.ados.labels)
    assert solver._n_exponents == len(solver.ados.exponents)
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4
    assert solver.rhs.dims == [[4 * solver._n_ados], [4 * solver._n_ados]]

def test_heomsolver_type_error_s0_8():
    with pytest.raises(TypeError):
        HEOMSolver('not a qobj', bath=_make_bosonic_bath(), max_depth=1)

def test_heomsolver_to_bath_invalid_s0_9():
    solver = _make_heom_solver()
    with pytest.raises(ValueError):
        solver._to_bath('not a bath')

def test_heomsolver_grad_n_s0_10():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    zero = tuple((0 for _ in solver.ados.dims))
    op = solver._grad_n(zero)
    assert op.shape == (solver._sup_shape, solver._sup_shape)
    one = solver.ados.next(zero, 0)
    op1 = solver._grad_n(one)
    vk = solver.ados.vk[0]
    expected = -vk
    arr = op1.to_array()
    np.testing.assert_allclose(np.diag(arr), expected, atol=1e-12)

def test_heomsolver_grad_prev_bosonic_s0_11():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    zero = tuple((0 for _ in solver.ados.dims))
    one = solver.ados.next(zero, 0)
    op = solver._grad_prev(one, 0)
    assert op.shape == (solver._sup_shape, solver._sup_shape)

def test_heomsolver_grad_next_bosonic_s0_12():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    zero = tuple((0 for _ in solver.ados.dims))
    op = solver._grad_next(zero, 0)
    assert op.shape == (solver._sup_shape, solver._sup_shape)

def test_heomsolver_rhs_structure_s0_13():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    rhs = solver.rhs
    assert isinstance(rhs, QobjEvo)
    n = solver._sup_shape * solver._n_ados
    assert rhs.dims == [[n], [n]]

def test_heomsolver_prepare_state_dims_mismatch_s0_14():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(3, 0))
    with pytest.raises(ValueError):
        solver._prepare_state(rho0)

def test_heomsolver_prepare_state_ados_bad_shape_s0_15():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    arr = np.zeros((3, 3, 3), dtype=complex)
    with pytest.raises(ValueError):
        solver._prepare_state(arr)

def test_heomsolver_prepare_state_bad_type_s0_16():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    with pytest.raises(TypeError):
        solver._prepare_state('bad')

def test_heomsolver_restore_state_s0_17():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    n = solver._sys_shape
    n_ados = solver._n_ados
    arr = np.zeros(n * n * n_ados, dtype=complex)
    arr[:n * n] = np.eye(n).ravel('F')
    from qutip.core import data as _data
    state = _data.create(arr)
    restored = solver._restore_state(state)
    assert isinstance(restored, HierarchyADOsState)
    np.testing.assert_allclose(restored.rho.full(), np.eye(n), atol=1e-12)

def test_heomsolver_run_store_ados_s0_18():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    solver.options['store_ados'] = True
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0, 0.3, 4)
    res = solver.run(rho0, tlist)
    assert len(res.ado_states) == 4
    assert isinstance(res.ado_states[0], HierarchyADOsState)

def test_heomsolver_initialize_stats_s0_19():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    stats = solver._initialize_stats()
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'
    assert stats['max_depth'] == 1
    assert 'init ados time' in stats
    assert 'init superop cache time' in stats
    assert 'init rhs time' in stats

def test_hsolver_dl_construction_s0_20():
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False
    assert solver.ados.max_depth == 2

def test_hsolver_dl_bnd_cut_approx_s0_21():
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True

def test_heomsolver_environment_api_invalid_s0_22():
    solver = _make_heom_solver()
    with pytest.raises(ValueError):
        solver._to_bath((object(), sigmaz()))

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s1(Q=None, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s1(max_depth=2, Nk=1):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s1(Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_heomsolver_combine_bath_exponents_mismatch_s1_1():
    Q1 = sigmaz()
    Q2 = sigmax()
    bath1 = _make_bosonic_bath_s1(Q=Q1, Nk=1)
    bath2 = _make_bosonic_bath_s1(Q=Q2, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=[bath1, bath2], max_depth=1)
    exps = solver._combine_bath_exponents([bath1, bath2])
    assert len(exps) == len(bath1.exponents) + len(bath2.exponents)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s2(Q=None, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s2(max_depth=2, Nk=1):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_hierarchy_ados_filter_level_only_s2_1():
    bath = _make_bosonic_bath_s2(Nk=2)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    labels0 = ados.filter(level=0)
    assert len(labels0) == 1
    assert all((sum(lbl) == 0 for lbl in labels0))
    labels1 = ados.filter(level=1)
    assert len(labels1) >= 1
    assert all((sum(lbl) == 1 for lbl in labels1))
    labels2 = ados.filter(level=2)
    assert all((sum(lbl) == 2 for lbl in labels2))

def test_hierarchy_ados_filter_mismatched_lengths_raises_s2_2():
    bath = _make_bosonic_bath_s2(Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    with pytest.raises(ValueError):
        ados.filter(tags=[None, None], dims=[None])

def test_hierarchy_ados_filter_no_match_returns_empty_s2_3():
    bath = _make_bosonic_bath_s2(Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    labels = ados.filter(tags=['nonexistent_tag_xyz'])
    assert labels == []

def test_heomsolver_steady_state_heomsolve_wrapper_s2_4():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0, 1, 3)
    result = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist)
    assert isinstance(result, HEOMResult)
    assert len(result.states) == 3

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, sigmaz, sigmax, destroy, tensor, identity
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s3(Q=None, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s3(max_depth=2, Nk=1):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def _combine_exponents(bath):
    solver = _make_heom_solver_s3(max_depth=1, Nk=1)
    return solver._combine_bath_exponents(bath)

def test_hierarchy_ados_filter_level_s3_1():
    """filter(level=...) returns only labels at that hierarchy depth."""
    bath = _make_bosonic_bath_s3(Nk=1)
    ados = HierarchyADOs(HEOMSolver._combine_bath_exponents(None, bath) if False else _combine_exponents(bath), max_depth=2)
    labels0 = ados.filter(level=0)
    assert labels0 == [(0, 0)]
    labels1 = ados.filter(level=1)
    assert len(labels1) == 2
    for lab in labels1:
        assert sum(lab) == 1
    labels2 = ados.filter(level=2)
    assert len(labels2) == 3
    for lab in labels2:
        assert sum(lab) == 2

def test_hierarchy_ados_filter_tags_s3_2():
    """filter(tags=...) matches the exponent tag attribute."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    labels = ados.filter(tags=[None])
    assert len(labels) == 2
    for lab in labels:
        assert sum(lab) == 1

def test_hierarchy_ados_filter_dims_s3_3():
    """filter(dims=...) matches the exponent dim attribute."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    labels = ados.filter(dims=[None])
    assert len(labels) == 2
    for lab in labels:
        assert sum(lab) == 1

def test_hierarchy_ados_filter_types_s3_4():
    """filter(types=...) matches the exponent type attribute."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    labels_r = ados.filter(types=['R'])
    assert len(labels_r) >= 1
    for lab in labels_r:
        assert sum(lab) == 1
    labels_i = ados.filter(types=['I'])
    for lab in labels_i:
        assert sum(lab) == 1

def test_hierarchy_ados_filter_combined_s3_5():
    """filter with multiple parameters must all match."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    labels = ados.filter(tags=[None], dims=[None], types=[None])
    assert len(labels) == 2
    for lab in labels:
        assert sum(lab) == 1

def test_hierarchy_ados_filter_mismatched_lengths_raises_s3_6():
    """filter with mismatched parameter list lengths raises ValueError."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(tags=[None], dims=[None, None])
