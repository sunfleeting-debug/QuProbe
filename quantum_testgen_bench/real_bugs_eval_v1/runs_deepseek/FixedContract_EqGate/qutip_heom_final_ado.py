# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver(max_depth=2, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath(lam=lam, gamma=gamma, T=T, Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_hierarchy_ados_labels_and_idx_s0_1():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    assert all((sum(lbl) <= 2 for lbl in ados.labels))
    assert (0,) * len(ados.exponents) in ados.labels
    for i, lbl in enumerate(ados.labels):
        assert ados.idx(lbl) == i
    from qutip import state_number_enumerate
    expected = list(state_number_enumerate(ados.dims, 2))
    assert ados.labels == expected

def test_hierarchy_ados_next_prev_s0_2():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = (0,) * len(ados.exponents)
    nxt = ados.next(zero, 0)
    assert nxt is not None
    assert nxt[0] == 1
    assert ados.prev(nxt, 0) == zero
    assert ados.prev(zero, 0) is None
    deep = tuple([2] + [0] * (len(ados.exponents) - 1))
    assert ados.next(deep, 0) is None

def test_hierarchy_ados_exps_s0_3():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = (0,) * len(ados.exponents)
    assert ados.exps(zero) == ()
    one = tuple([1] + [0] * (len(ados.exponents) - 1))
    exps = ados.exps(one)
    assert len(exps) == 1
    assert exps[0] is ados.exponents[0]

def test_hierarchy_ados_filter_level_s0_4():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    lvl0 = ados.filter(level=0)
    assert lvl0 == [(0,) * len(ados.exponents)]
    lvl1 = ados.filter(level=1)
    assert all((sum(lbl) == 1 for lbl in lvl1))
    assert len(lvl1) == len(ados.exponents)

def test_hierarchy_ados_filter_errors_s0_5():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(tags=[None, None], dims=[None])
    with pytest.raises(ValueError):
        ados.filter(level=1, tags=[None, None, None])

def test_hierarchy_ados_state_extract_s0_6():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    n_ados = len(ados.labels)
    rho = Qobj(np.eye(n) / n, dims=[[2], [2]])
    ado_state = np.zeros((n_ados, n, n), dtype=complex)
    for i in range(n_ados):
        ado_state[i] = np.eye(n) * (i + 1)
    state = HierarchyADOsState(rho, ados, ado_state)
    extracted = state.extract(0)
    assert isinstance(extracted, Qobj)
    assert np.allclose(extracted.full(), np.eye(n))
    zero_label = (0,) * len(ados.exponents)
    extracted2 = state.extract(zero_label)
    assert np.allclose(extracted2.full(), np.eye(n))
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

def test_heomsolver_combine_bath_exponents_mismatch_s0_9():
    bath1 = _make_bosonic_bath(Q=sigmaz(), Nk=1)
    bath2 = _make_bosonic_bath(Q=identity(3), Nk=1)
    with pytest.raises(ValueError):
        HEOMSolver(0.5 * sigmaz(), bath=[bath1, bath2], max_depth=1)

def test_heomsolver_grad_n_s0_10():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    zero = (0,) * len(solver.ados.exponents)
    op = solver._grad_n(zero)
    assert op.shape == (solver._sup_shape, solver._sup_shape)
    assert np.allclose(op.to_array(), 0.0)

def test_heomsolver_grad_prev_next_bosonic_s0_11():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    one = tuple([1] + [0] * (len(solver.ados.exponents) - 1))
    op_prev = solver._grad_prev(one, 0)
    assert op_prev.shape == (solver._sup_shape, solver._sup_shape)
    op_next = solver._grad_next(one, 0)
    assert op_next.shape == (solver._sup_shape, solver._sup_shape)

def test_heomsolver_rhs_hermiticity_preservation_s0_12():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    n = solver._sys_shape
    n_ados = solver._n_ados
    rng = np.random.default_rng(42)
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    rho = (A + A.conj().T) / 2
    full = np.zeros((n_ados, n, n), dtype=complex)
    full[0] = rho
    vec = full.reshape(-1)
    rhs_mat = solver.rhs(0).full()
    out = rhs_mat @ vec
    out_full = out.reshape((n_ados, n, n))
    assert np.allclose(out_full[0], out_full[0].conj().T, atol=1e-10)

def test_heomsolver_prepare_state_errors_s0_13():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    with pytest.raises(TypeError):
        solver._prepare_state(12345)
    with pytest.raises(ValueError):
        solver._prepare_state(np.zeros((3, 3, 3), dtype=complex))
    with pytest.raises(ValueError):
        solver._prepare_state(Qobj(np.eye(3), dims=[[3], [3]]))

def test_heomsolver_restore_state_roundtrip_s0_14():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    n = solver._sys_shape
    n_ados = solver._n_ados
    rho0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    prepared = solver._prepare_state(rho0)
    restored = solver._restore_state(prepared)
    assert isinstance(restored, HierarchyADOsState)
    assert np.allclose(restored.rho.full(), rho0.full())

def test_heomsolver_steady_state_time_dependent_error_s0_15():
    H = QobjEvo([[sigmaz(), lambda t: 1.0]])
    bath = _make_bosonic_bath(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=1)
    with pytest.raises(ValueError):
        solver.steady_state(use_mkl=False)

def test_heomsolver_run_store_ados_s0_16():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath(Nk=1, lam=0.05, gamma=0.5, T=1.0)
    solver = HEOMSolver(H, bath=bath, max_depth=1, options={'store_ados': True, 'store_states': True})
    rho0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    tlist = np.linspace(0, 0.3, 4)
    res = solver.run(rho0, tlist)
    assert len(res.ado_states) == 4
    assert res.final_ado_state is not None

def test_heomsolver_start_s0_17():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    rho0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    solver.start(rho0, 0.0)
    assert solver._integrator is not None

def test_hsolverdl_construction_s0_18():
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmaz(), coup_strength=0.05, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5)
    assert solver.coup_strength == 0.05
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False
    assert solver.ados.max_depth == 1

def test_hsolverdl_bnd_cut_approx_s0_19():
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmaz(), coup_strength=0.05, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True

def test_heomsolver_environment_api_s0_20():
    from qutip.core.environment import ExponentialBosonicEnvironment
    env = ExponentialBosonicEnvironment(ck_real=[0.1], vk_real=[0.5], ck_imag=[0.0], vk_imag=[0.0])
    H = 0.5 * sigmaz()
    solver = HEOMSolver(H, bath=(env, sigmaz()), max_depth=1)
    assert solver._n_exponents >= 1

def test_heomsolver_invalid_bath_spec_s0_21():
    with pytest.raises(ValueError):
        HEOMSolver(0.5 * sigmaz(), bath='not a bath', max_depth=1)

def test_gather_heom_rhs_s0_22():
    from qutip.solver.heom.bofin_solvers import _GatherHEOMRHS
    from qutip.core import data as _data
    f_idx = lambda x: x
    gather = _GatherHEOMRHS(f_idx, block=2, nhe=2)
    op = _data.identity(2, dtype='csr')
    gather.add_op(0, 0, op)
    gather.add_op(0, 1, op)
    result = gather.gather()
    assert result.shape == (4, 4)
    arr = result.to_array()
    assert np.allclose(arr[:2, :2], np.eye(2))
    assert np.allclose(arr[:2, 2:4], np.eye(2))
    assert np.allclose(arr[2:, :2], 0.0)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, destroy, num, identity
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s1(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s1(max_depth=2, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s1(lam=lam, gamma=gamma, T=T, Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_heomsolve_returns_result_with_expected_structure_s1_1():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0.0, 0.5, 5)
    res = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist)
    assert isinstance(res, HEOMResult)
    assert len(res.times) == len(tlist)
    assert np.allclose(res.times, tlist)
    final = res.states[-1]
    assert abs(final.tr() - 1.0) < 1e-06
    assert (res.states[0] - rho0).norm() < 1e-10

def test_heomsolve_with_e_ops_and_args_s1_2():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0.0, 0.4, 4)
    e_ops = [sigmaz()]
    res = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist, e_ops=e_ops)
    assert len(res.expect) == 1
    assert len(res.expect[0]) == len(tlist)
    assert abs(res.expect[0][0] - 1.0) < 1e-08

def test_hierarchy_ados_filter_by_level_s1_3():
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    level0 = ados.filter(level=0)
    assert level0 == [(0, 0)]
    level1 = ados.filter(level=1)
    assert len(level1) == 2
    for label in level1:
        assert sum(label) == 1
    level2 = ados.filter(level=2)
    assert len(level2) == 3
    for label in level2:
        assert sum(label) == 2

def test_hierarchy_ados_filter_by_tags_s1_4():
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    tags = [exp.tag for exp in ados.exponents]
    assert len(tags) == 2
    filtered = ados.filter(tags=[tags[0]])
    assert len(filtered) >= 1
    for label in filtered:
        assert sum(label) == 1
    filtered_wild = ados.filter(tags=[None])
    assert len(filtered_wild) == len(ados.filter(level=1))

def test_hierarchy_ados_filter_invalid_lengths_s1_5():
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    tags = [exp.tag for exp in ados.exponents]
    with pytest.raises(ValueError):
        ados.filter(tags=tags, dims=[None])

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, destroy, num, identity
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s2(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s2(max_depth=2, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(lam=lam, gamma=gamma, T=T, Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_heomsolve_returns_result_with_expected_structure_s2_1():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0.0, 0.5, 5)
    res = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist)
    assert isinstance(res, HEOMResult)
    assert len(res.times) == len(tlist)
    assert np.allclose(res.times, tlist)
    final = res.states[-1]
    assert abs(final.tr() - 1.0) < 1e-06
    assert (res.states[0] - rho0).norm() < 1e-10

def test_heomsolve_with_e_ops_and_args_s2_2():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0.0, 0.4, 4)
    e_ops = [sigmaz()]
    res = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist, e_ops=e_ops)
    assert len(res.expect) == 1
    assert len(res.expect[0]) == len(tlist)
    assert abs(res.expect[0][0] - 1.0) < 1e-08

def test_hierarchy_ados_filter_by_level_s2_3():
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    level0 = ados.filter(level=0)
    assert level0 == [(0, 0)]
    level1 = ados.filter(level=1)
    assert len(level1) == 2
    for label in level1:
        assert sum(label) == 1
    level2 = ados.filter(level=2)
    assert len(level2) == 3
    for label in level2:
        assert sum(label) == 2

def test_hierarchy_ados_filter_by_tags_s2_4():
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    tags = [exp.tag for exp in ados.exponents]
    assert len(tags) == 2
    filtered = ados.filter(tags=[tags[0]])
    assert len(filtered) >= 1
    for label in filtered:
        assert sum(label) == 1
    filtered_wild = ados.filter(tags=[None])
    assert len(filtered_wild) == len(ados.filter(level=1))

def test_hierarchy_ados_filter_by_types_s2_5():
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    types = [exp.type for exp in ados.exponents]
    filtered = ados.filter(types=[types[0]])
    assert len(filtered) >= 1
    for label in filtered:
        assert sum(label) == 1
    type_name = types[0].name
    filtered_str = ados.filter(types=[type_name])
    assert len(filtered_str) >= 1
    filtered_wild = ados.filter(types=[None])
    assert len(filtered_wild) == len(ados.filter(level=1))

def test_hierarchy_ados_filter_invalid_lengths_s2_6():
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    tags = [exp.tag for exp in ados.exponents]
    with pytest.raises(ValueError):
        ados.filter(tags=tags, dims=[None])

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, destroy, num, identity
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s3(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s3(max_depth=2, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(lam=lam, gamma=gamma, T=T, Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_hierarchy_ados_filter_level_only_s3_1():
    """filter(level=...) returns only labels at that depth."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels0 = ados.filter(level=0)
    assert labels0 == [(0, 0)]
    labels1 = ados.filter(level=1)
    assert len(labels1) == 2
    for lab in labels1:
        assert sum(lab) == 1
    labels2 = ados.filter(level=2)
    for lab in labels2:
        assert sum(lab) == 2

def test_hierarchy_ados_filter_tags_s3_2():
    """filter(tags=...) filters by exponent tag."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels = ados.filter(tags=[None])
    assert len(labels) >= 1
    for lab in labels:
        assert sum(lab) == 1
    labels_none = ados.filter(tags=['nonexistent_tag_xyz'])
    assert labels_none == []

def test_hierarchy_ados_filter_dims_s3_3():
    """filter(dims=...) filters by exponent dim."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels = ados.filter(dims=[None])
    assert len(labels) >= 1
    for lab in labels:
        assert sum(lab) == 1
    labels_none = ados.filter(dims=[999])
    assert labels_none == []

def test_hierarchy_ados_filter_types_s3_4():
    """filter(types=...) filters by exponent type (str or actual type)."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels_R = ados.filter(types=['R'])
    for lab in labels_R:
        assert sum(lab) == 1
    labels_RI = ados.filter(types=['RI'])
    for lab in labels_RI:
        assert sum(lab) == 1
    labels_actual = ados.filter(types=[BathExponent.types.R])
    assert set(labels_actual) == set(labels_R)
    with pytest.raises(KeyError):
        ados.filter(types=['Z'])

def test_hierarchy_ados_filter_combined_s3_5():
    """filter with multiple parameters combined."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels = ados.filter(tags=[None], dims=[None], types=['R'])
    for lab in labels:
        assert sum(lab) == 1
    labels_lvl = ados.filter(level=1, tags=[None])
    assert set(labels_lvl) == set(ados.filter(level=1))

def test_hierarchy_ados_filter_mismatched_lengths_raises_s3_6():
    """filter with mismatched parameter list lengths raises ValueError."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    with pytest.raises(ValueError):
        ados.filter(tags=[None], dims=[None, None])

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bath(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_solver(H=None, Q=None, max_depth=2, **kw):
    if H is None:
        H = 0.5 * sigmaz()
    if Q is None:
        Q = sigmax()
    bath = _make_bath(Q)
    return HEOMSolver(H, bath=bath, max_depth=max_depth, **kw)

def test_fceg_r1_ados_next_prev_roundtrip_s4_1():
    Q = sigmax()
    bath = _make_bath(Q)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    label = tuple((0 for _ in ados.dims))
    nxt = ados.next(label, 0)
    assert nxt is not None
    assert ados.prev(nxt, 0) == label
    assert ados.prev(label, 0) is None
    deep = tuple((ados.max_depth for _ in ados.dims))
    assert ados.next(deep, 0) is None

def test_fceg_r1_ados_exps_and_filter_s4_2():
    Q = sigmax()
    bath = _make_bath(Q)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    label = tuple((0 for _ in ados.dims))
    assert ados.exps(label) == ()
    all_labels = ados.filter()
    assert all_labels == ados.labels
    lvl1 = ados.filter(level=1)
    assert all((sum(l) == 1 for l in lvl1))
    with pytest.raises(ValueError):
        ados.filter(tags=[None], dims=[None, None])

def test_fceg_r1_to_bath_identity_and_combine_s4_3():
    Q = sigmax()
    bath = _make_bath(Q)
    solver = _make_solver(Q=Q)
    assert solver._to_bath(bath) is bath
    exps = solver._combine_bath_exponents(bath)
    assert isinstance(exps, list)
    assert all((isinstance(e, BathExponent) for e in exps))
    dims0 = exps[0].Q._dims
    assert all((e.Q._dims == dims0 for e in exps))

def test_fceg_r1_to_bath_invalid_raises_s4_4():
    solver = _make_solver()
    with pytest.raises(ValueError):
        solver._to_bath('not a bath')

def test_fceg_r1_grad_n_matches_vk_sum_s4_5():
    Q = sigmax()
    solver = _make_solver(Q=Q, max_depth=2)
    label = tuple((0 for _ in solver.ados.dims))
    op = solver._grad_n(label)
    assert op.shape == (solver._sup_shape, solver._sup_shape)
    dense = op.to_array()
    np.testing.assert_allclose(dense, 0.0, atol=1e-12)
    label2 = tuple((1 if i == 0 else 0 for i in range(len(solver.ados.dims))))
    op2 = solver._grad_n(label2)
    vk_sum = sum((label2[i] * solver.ados.vk[i] for i in range(len(solver.ados.vk))))
    expected = -vk_sum * np.eye(solver._sup_shape, dtype=complex)
    np.testing.assert_allclose(op2.to_array(), expected, rtol=1e-10, atol=1e-12)

def test_fceg_r1_grad_next_bosonic_formula_s4_6():
    Q = sigmax()
    solver = _make_solver(Q=Q, max_depth=2)
    label = tuple((0 for _ in solver.ados.dims))
    op = solver._grad_next_bosonic(label, 0)
    from qutip.core.superoperator import spre, spost
    expected = -1j * (spre(Q) - spost(Q)).full()
    np.testing.assert_allclose(op.to_array(), expected, rtol=1e-10, atol=1e-12)

def test_fceg_r1_grad_prev_bosonic_R_type_s4_7():
    Q = sigmax()
    solver = _make_solver(Q=Q, max_depth=2)
    k = None
    for i, e in enumerate(solver.ados.exponents):
        if e.type == BathExponent.types.R:
            k = i
            break
    assert k is not None
    label = tuple((1 if i == k else 0 for i in range(len(solver.ados.dims))))
    op = solver._grad_prev_bosonic(label, k)
    from qutip.core.superoperator import spre, spost
    ck = solver.ados.ck[k]
    expected = -1j * label[k] * ck * (spre(Q) - spost(Q)).full()
    np.testing.assert_allclose(op.to_array(), expected, rtol=1e-10, atol=1e-12)

def test_fceg_r1_prepare_restore_state_roundtrip_s4_8():
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    solver = _make_solver(max_depth=1)
    state = solver._prepare_state(rho_q)
    restored = solver._restore_state(state)
    np.testing.assert_allclose(restored.rho.full(), rho_q.full(), rtol=1e-10, atol=1e-12)
    assert restored._ado_state.shape == (solver._n_ados, d, d)

def test_fceg_r1_prepare_state_invalid_dims_raises_s4_9():
    solver = _make_solver(max_depth=1)
    rho_bad = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError):
        solver._prepare_state(rho_bad)

def test_fceg_r1_ados_state_extract_s4_10():
    rng = np.random.default_rng(7)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    solver = _make_solver(max_depth=1)
    state = solver._prepare_state(rho_q)
    ado_state = solver._restore_state(state)
    extracted = ado_state.extract(0)
    np.testing.assert_allclose(extracted.full(), rho_q.full(), rtol=1e-10, atol=1e-12)
    label0 = tuple((0 for _ in solver.ados.dims))
    extracted2 = ado_state.extract(label0)
    np.testing.assert_allclose(extracted2.full(), rho_q.full(), rtol=1e-10, atol=1e-12)

def test_fceg_r1_heomsolve_complex_state_trace_conservation_s4_11():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho0 = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    H = 0.5 * sigmaz()
    Q = sigmax()
    bath = _make_bath(Q, lam=0.05, gamma=0.5, T=1.0, Nk=1)
    tlist = np.linspace(0, 0.5, 6)
    res = heomsolve(H, bath, max_depth=1, state0=rho0, tlist=tlist)
    assert len(res.states) == len(tlist)
    for st in res.states:
        assert abs(st.tr() - 1.0) < 1e-06
    for st in res.states:
        np.testing.assert_allclose(st.full(), st.full().conj().T, rtol=1e-08, atol=1e-10)

def test_fceg_r1_heomsolve_steady_state_complex_s4_12():
    H = 0.5 * sigmaz()
    Q = sigmax()
    bath = _make_bath(Q, lam=0.05, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=1)
    ss, ss_ados = solver.steady_state(use_mkl=False)
    assert abs(ss.tr() - 1.0) < 1e-06
    np.testing.assert_allclose(ss.full(), ss.full().conj().T, rtol=1e-08, atol=1e-10)
    evals = np.linalg.eigvalsh(ss.full())
    assert np.all(evals > -1e-08)
    np.testing.assert_allclose(ss_ados.extract(0).full(), ss.full(), rtol=1e-08, atol=1e-10)

def test_fceg_r1_hsolverdl_run_complex_state_s4_13():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho0 = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmax(), coup_strength=0.05, temperature=1.0, N_cut=1, N_exp=1, cut_freq=0.5)
    tlist = np.linspace(0, 0.3, 5)
    res = solver.run(rho0, tlist)
    assert len(res.states) == len(tlist)
    for st in res.states:
        assert abs(st.tr() - 1.0) < 1e-06
        np.testing.assert_allclose(st.full(), st.full().conj().T, rtol=1e-08, atol=1e-10)

def test_fceg_r1_heom_result_e_op_func_s4_14():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho0 = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    H = 0.5 * sigmaz()
    Q = sigmax()
    bath = _make_bath(Q, lam=0.05, gamma=0.5, T=1.0, Nk=1)
    tlist = np.linspace(0, 0.3, 4)
    res = heomsolve(H, bath, max_depth=1, state0=rho0, tlist=tlist, e_ops=[sigmaz()])
    assert len(res.expect) == 1
    for v in res.expect[0]:
        assert abs(v.imag) < 1e-08
        assert -1.0 - 1e-06 <= v.real <= 1.0 + 1e-06

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bath_s5(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_solver_s5(H=None, Q=None, max_depth=2, **kw):
    if H is None:
        H = 0.5 * sigmaz()
    if Q is None:
        Q = sigmax()
    bath = _make_bath_s5(Q)
    return HEOMSolver(H, bath=bath, max_depth=max_depth, **kw)

def test_fceg_r1_is_environment_api_s5_1():
    solver = _make_solver_s5()
    assert solver._is_environment_api('foo') is False
    assert solver._is_environment_api([1]) is False
    assert solver._is_environment_api([1, sigmax()]) is False
    from qutip.core.environment import BosonicEnvironment

    class _DummyBosonicEnvironment(BosonicEnvironment):

        def correlation_function(self, *args, **kwargs):
            return 0.0

        def power_spectrum(self, *args, **kwargs):
            return 0.0

        def spectral_density(self, *args, **kwargs):
            return 0.0
    env = _DummyBosonicEnvironment()
    assert solver._is_environment_api([env, 'not a Qobj']) is False
    assert solver._is_environment_api([env, sigmax()]) is True

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s6(seed=42, Nk=1):
    rng = np.random.default_rng(seed)
    Q = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    bath = BosonicBath(Q=Q, ck_real=[0.5 + 0.1j], vk_real=[0.3], ck_imag=[0.2 - 0.05j], vk_imag=[0.4])
    return bath

def _make_solver_s6(seed=42, max_depth=2):
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    H = (H + H.dag()) * 0.5
    bath = _make_bosonic_bath_s6(seed=seed)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_fceg_r2_hierarchy_next_prev_roundtrip_s6_1():
    """[O3] next/prev round-trip on a multi-exponent hierarchy."""
    bath = _make_bosonic_bath_s6(seed=1)
    ados = HierarchyADOs(bath.exponents, max_depth=3)
    label = tuple([0] * len(ados.exponents))
    nxt = ados.next(label, 0)
    assert nxt is not None
    assert nxt[0] == 1
    back = ados.prev(nxt, 0)
    assert back == label
    assert ados.prev(label, 0) is None
    deep = tuple([ados.max_depth] + [0] * (len(ados.exponents) - 1))
    assert ados.next(deep, 0) is None

def test_fceg_r2_hierarchy_filter_level_and_errors_s6_2():
    """[O4] filter level semantics and documented ValueError contracts."""
    bath = _make_bosonic_bath_s6(seed=2)
    ados = HierarchyADOs(bath.exponents, max_depth=3)
    lvl0 = ados.filter(level=0)
    assert lvl0 == [tuple([0] * len(ados.exponents))]
    lvl1 = ados.filter(level=1)
    assert all((sum(l) == 1 for l in lvl1))
    assert len(lvl1) == len(ados.exponents)
    with pytest.raises(ValueError):
        ados.filter(tags=[None, None], dims=[None])
    with pytest.raises(ValueError):
        ados.filter(tags=[None] * (ados.max_depth + 1))
    with pytest.raises(ValueError):
        ados.filter(level=2, tags=[None])

def test_fceg_r2_grad_next_bosonic_matches_pre_minus_post_s6_3():
    """[O1] _grad_next_bosonic equals -1j * (spre(Q) - spost(Q))."""
    solver = _make_solver_s6(seed=4, max_depth=2)
    n_exp = len(solver.ados.exponents)
    label = tuple([0] * n_exp)
    for k in range(n_exp):
        op = solver._grad_next_bosonic(label, k)
        expected = -1j * solver._s_pre_minus_post_Q[k].to_array()
        np.testing.assert_allclose(op.to_array(), expected, rtol=1e-10, atol=1e-12)

def test_fceg_r2_grad_prev_bosonic_R_type_s6_4():
    """[O1] _grad_prev_bosonic for R-type exponent matches formula."""
    rng = np.random.default_rng(5)
    Q = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    bath = BosonicBath(Q=Q, ck_real=[0.7 + 0.2j], vk_real=[0.5], ck_imag=[], vk_imag=[])
    H = Qobj(np.diag([0.1, -0.1]))
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    assert solver.ados.exponents[0].type == BathExponent.types.R
    label = (1,)
    op = solver._grad_prev_bosonic(label, 0)
    ck = solver.ados.ck[0]
    expected = -1j * label[0] * ck * solver._s_pre_minus_post_Q[0].to_array()
    np.testing.assert_allclose(op.to_array(), expected, rtol=1e-10, atol=1e-12)

def test_fceg_r2_rhs_hermiticity_structure_s6_5():
    """[O4] RHS is a QobjEvo with expected dims and block structure."""
    solver = _make_solver_s6(seed=6, max_depth=2)
    rhs = solver.rhs
    n = solver._sup_shape * solver._n_ados
    assert rhs.dims == [[n], [n]]
    mat = rhs(0).full()
    assert mat.shape == (n, n)
    assert np.any(np.abs(mat) > 0)

def test_fceg_r2_prepare_restore_state_roundtrip_s6_6():
    """[O3] _prepare_state then _restore_state recovers rho."""
    solver = _make_solver_s6(seed=7, max_depth=2)
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = Qobj(A @ A.conj().T / np.trace(A @ A.conj().T))
    state = solver._prepare_state(rho)
    restored = solver._restore_state(state)
    np.testing.assert_allclose(restored.rho.full(), rho.full(), rtol=1e-10, atol=1e-12)
    assert restored._ado_state.shape == (solver._n_ados, 2, 2)

def test_fceg_r2_prepare_state_errors_s6_7():
    """[O4] Documented TypeError/ValueError contracts for _prepare_state."""
    solver = _make_solver_s6(seed=8, max_depth=2)
    with pytest.raises(ValueError):
        solver._prepare_state(Qobj(np.eye(3) / 3))
    with pytest.raises(ValueError):
        solver._prepare_state(np.zeros((2, 2, 2)))
    with pytest.raises(TypeError):
        solver._prepare_state('not a state')

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s7(seed=42, Nk=1):
    rng = np.random.default_rng(seed)
    Q = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    bath = BosonicBath(Q=Q, ck_real=[0.5 + 0.1j], vk_real=[0.3], ck_imag=[0.2 - 0.05j], vk_imag=[0.4])
    return bath

def _make_solver_s7(seed=42, max_depth=2):
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    H = (H + H.dag()) * 0.5
    bath = _make_bosonic_bath_s7(seed=seed)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_fceg_r2_grad_n_linear_in_label_s7_1():
    """[O1] _grad_n is linear in the label with coefficients -vk."""
    solver = _make_solver_s7(seed=3, max_depth=2)
    vk = solver.ados.vk
    n_exp = len(vk)
    label_a = tuple([0] * n_exp)
    label_b = tuple([1] + [0] * (n_exp - 1))
    op_a = solver._grad_n(label_a)
    op_b = solver._grad_n(label_b)
    arr_a = op_a.to_array() if hasattr(op_a, 'to_array') else np.asarray(op_a)
    np.testing.assert_allclose(arr_a, np.zeros_like(arr_a), rtol=1e-12, atol=1e-12)
    expected = -vk[0] * np.eye(solver._sup_shape)
    got = op_b.to_array() if hasattr(op_b, 'to_array') else np.asarray(op_b)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)
