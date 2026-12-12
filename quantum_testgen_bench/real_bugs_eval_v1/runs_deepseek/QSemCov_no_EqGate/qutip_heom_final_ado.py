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
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s4(Q, ck_list, vk_list, types=None):
    """Build a BosonicBath with explicit exponents (complex ck allowed)."""
    if types is None:
        types = [BathExponent.types.R] * len(ck_list)
    exps = []
    for ck, vk, t in zip(ck_list, vk_list, types):
        exps.append(BathExponent(t, Q=Q, ck=ck, vk=vk))
    return BosonicBath(Q, exps)

def _make_fermionic_bath(Q, ck_list, vk_list, types):
    exps = []
    for ck, vk, t in zip(ck_list, vk_list, types):
        exps.append(BathExponent(t, Q=Q, ck=ck, vk=vk))
    return FermionicBath(Q, exps)

def test_qsc_r1_hsolverdl_basic_s4_1():
    """HSolverDL must build a valid HEOMSolver and evolve."""
    H = sigmaz() * 0.5
    coup = sigmax()
    solver = HSolverDL(H, coup, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=1, cut_freq=0.5)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 1
    assert solver.bnd_cut_approx is False
    rho0 = Qobj(np.array([[0.6, 0.2], [0.2, 0.4]]), dims=[[2], [2]])
    tlist = np.linspace(0, 0.05, 4)
    res = solver.run(rho0, tlist)
    assert len(res.states) == len(tlist)
    np.testing.assert_allclose(res.states[-1].tr(), 1.0, rtol=1e-06, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s5(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s5(H=None, Q=None, max_depth=2, **bath_kwargs):
    if H is None:
        H = sigmaz() * 0.5
    if Q is None:
        Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, **bath_kwargs)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_qsc_r2_extract_transpose_nontrivial_s5_1():
    """extract must return the transpose of the stored ADO slice, not identity."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    n = 2
    n_ados = len(ados.labels)
    rng = np.random.default_rng(42)
    ado_state = rng.normal(size=(n_ados, n, n)) + 1j * rng.normal(size=(n_ados, n, n))
    rho = Qobj(np.eye(n) / n, dims=[[n], [n]])
    state = HierarchyADOsState(rho, ados, ado_state)
    for idx in range(n_ados):
        out = state.extract(idx)
        expected = ado_state[idx, :].T
        np.testing.assert_allclose(out.full(), expected, rtol=1e-12, atol=1e-12)
        assert not np.allclose(out.full(), np.eye(n))
    label = ados.labels[0]
    out_label = state.extract(label)
    np.testing.assert_allclose(out_label.full(), ado_state[ados.idx(label), :].T, rtol=1e-12, atol=1e-12)

def test_qsc_r2_spreQdag_spostQdag_nontrivial_s5_2():
    """spre(op.dag()) and spost(op.dag()) must reflect the adjoint of Q."""
    rng = np.random.default_rng(7)
    Qmat = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q = Qobj(Qmat, dims=[[2], [2]])
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    from qutip.core.superoperator import spre, spost
    for k, exp in enumerate(solver.ados.exponents):
        Qk = exp.Q
        expected_spre = spre(Qk.dag()).data.to_array()
        expected_spost = spost(Qk.dag()).data.to_array()
        got_spre = solver._spreQdag[k].to_array()
        got_spost = solver._spostQdag[k].to_array()
        np.testing.assert_allclose(got_spre, expected_spre, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(got_spost, expected_spost, rtol=1e-12, atol=1e-12)
        assert not np.allclose(Qk.dag().full(), Qk.full())

def test_qsc_r2_initialize_stats_keys_s5_3():
    """_initialize_stats must populate all documented keys with exact values."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=3)
    stats = solver._initialize_stats()
    for key in ('init time', 'init ados time', 'init superop cache time', 'init rhs time', 'solver', 'max_depth'):
        assert key in stats
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'
    assert stats['max_depth'] == 3
    assert stats['init ados time'] >= 0.0
    assert stats['init superop cache time'] >= 0.0
    assert stats['init rhs time'] >= 0.0
    base = stats['init time'] - (stats['init ados time'] + stats['init superop cache time'] + stats['init rhs time'])
    assert base >= 0.0

def test_qsc_r2_steady_state_hermitian_symmetrization_s5_4():
    """steady_state must symmetrize the raw solution via data.adjoint."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, lam=0.05, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rho_ss, _ = solver.steady_state(use_mkl=False)
    arr = rho_ss.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-12, atol=1e-12)
    assert abs(np.trace(arr) - 1.0) < 1e-08

def test_qsc_r2_hierarchy_filter_no_filters_s5_5():
    """filter() with no filters returns all labels (line 297)."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    labels = ados.filter()
    assert labels == ados.labels[:]
    assert len(labels) == len(ados.labels)

def test_qsc_r2_hierarchy_filter_level_mismatch_raises_s5_6():
    """filter() with level != n raises ValueError (line 303)."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError, match='level parameter'):
        ados.filter(level=2, tags=['R'])

def test_qsc_r2_hierarchy_filter_level_only_s5_7():
    """filter(level=...) returns labels with matching total excitation."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    labels = ados.filter(level=1)
    assert all((sum(lbl) == 1 for lbl in labels))
    assert len(labels) > 0

def test_qsc_r2_heomsolve_matches_solver_run_s5_8():
    """heomsolve must match HEOMSolver.run on the same complex input."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    rho0 = Qobj(np.array([[0.6, 0.2j], [-0.2j, 0.4]]), dims=[[2], [2]])
    tlist = np.linspace(0.0, 0.1, 5)
    res1 = heomsolve(H, bath, 2, rho0, tlist)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    res2 = solver.run(rho0, tlist)
    for s1, s2 in zip(res1.states, res2.states):
        np.testing.assert_allclose(s1.full(), s2.full(), rtol=1e-08, atol=1e-08)

def test_qsc_r2_grad_next_bosonic_exact_s5_9():
    """_grad_next_bosonic must equal -1j * (spre - spost)(Q)."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    H = sigmaz() * 0.5
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    from qutip.core.superoperator import spre, spost
    for k, exp in enumerate(solver.ados.exponents):
        he_n = tuple((1 if i == k else 0 for i in range(len(solver.ados.dims))))
        op = solver._grad_next_bosonic(he_n, k)
        Qk = exp.Q
        expected = -1j * (spre(Qk).data - spost(Qk).data).to_array()
        np.testing.assert_allclose(op.to_array(), expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_grad_n_exact_s5_10():
    """_grad_n must equal -sum(he_n[i] * vk[i]) * I."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    H = sigmaz() * 0.5
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    he_n = tuple((1 for _ in solver.ados.dims))
    op = solver._grad_n(he_n)
    vk = solver.ados.vk
    vk_sum = sum((he_n[i] * vk[i] for i in range(len(vk))))
    expected = -vk_sum * np.eye(solver._sup_shape)
    np.testing.assert_allclose(op.to_array(), expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_prepare_restore_roundtrip_s5_11():
    """_prepare_state followed by _restore_state recovers the input rho."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rng = np.random.default_rng(11)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    prepared = solver._prepare_state(rho_q)
    restored = solver._restore_state(prepared)
    np.testing.assert_allclose(restored.rho.full(), rho, rtol=1e-10, atol=1e-10)

def test_qsc_r2_prepare_state_invalid_shape_raises_s5_12():
    """_prepare_state raises ValueError for wrong ADO shape."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    bad = np.zeros((3, 3, 3), dtype=complex)
    with pytest.raises(ValueError, match='shape'):
        solver._prepare_state(bad)

def test_qsc_r2_prepare_state_invalid_type_raises_s5_13():
    """_prepare_state raises TypeError for unsupported input type."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    with pytest.raises(TypeError, match='Initial ADOs'):
        solver._prepare_state('not a state')

def test_qsc_r2_prepare_state_wrong_dims_raises_s5_14():
    """_prepare_state raises ValueError for mismatched rho dims."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rho_bad = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError, match='dims'):
        solver._prepare_state(rho_bad)

def test_qsc_r2_combine_bath_exponents_dim_mismatch_raises_s5_15():
    """_combine_bath_exponents raises for mixed coupling dims."""
    H = sigmaz() * 0.5
    Q1 = sigmax()
    Q2 = Qobj(np.eye(3), dims=[[3], [3]])
    bath1 = _make_bosonic_bath_s5(Q1, Nk=1)
    bath2 = _make_bosonic_bath_s5(Q2, Nk=1)
    with pytest.raises(ValueError, match='dimensions'):
        HEOMSolver(H, bath=[bath1, bath2], max_depth=2)

def test_qsc_r2_to_bath_invalid_raises_s5_16():
    """_to_bath raises ValueError for an invalid bath spec."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    with pytest.raises(ValueError, match='Environments must be passed'):
        solver._to_bath('not a bath')

def test_qsc_r2_hsolverdl_run_s5_17():
    """HSolverDL must construct and run, producing a valid density matrix."""
    H = sigmaz() * 0.5
    Q = sigmax()
    solver = HSolverDL(H, Q, coup_strength=0.05, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]), dims=[[2], [2]])
    tlist = np.linspace(0.0, 0.1, 4)
    res = solver.run(rho0, tlist)
    final = res.states[-1]
    assert abs(final.tr() - 1.0) < 1e-06
    np.testing.assert_allclose(final.full(), final.full().conj().T, rtol=1e-06, atol=1e-06)

def test_qsc_r2_hierarchy_next_prev_exps_s5_18():
    """next/prev/exps must obey exact excitation arithmetic."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    label = tuple((0 for _ in ados.dims))
    nxt = ados.next(label, 0)
    assert nxt is not None
    assert nxt[0] == 1
    assert sum(nxt) == 1
    prv = ados.prev(nxt, 0)
    assert prv == label
    assert ados.prev(label, 0) is None
    deep = tuple((ados.max_depth if i == 0 else 0 for i in range(len(ados.dims))))
    assert ados.next(deep, 0) is None
    exps = ados.exps(nxt)
    assert len(exps) == 1
    assert exps[0] is ados.exponents[0]

def test_qsc_r2_e_op_func_variants_s5_19():
    """_e_op_func must handle Qobj, QobjEvo, and callable e_ops."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]), dims=[[2], [2]])
    tlist = np.linspace(0.0, 0.1, 3)
    res = solver.run(rho0, tlist, e_ops=[sigmaz()])
    assert len(res.expect) == 1
    assert len(res.expect[0]) == len(tlist)
    res2 = solver.run(rho0, tlist, e_ops=[QobjEvo(sigmaz())])
    assert len(res2.expect) == 1

    def my_e_op(t, ado_state):
        return ado_state.rho.tr()
    res3 = solver.run(rho0, tlist, e_ops=[my_e_op])
    assert len(res3.expect) == 1
    np.testing.assert_allclose(res3.expect[0], np.ones(len(tlist)), rtol=1e-06, atol=1e-06)
    with pytest.raises(TypeError, match='unsupported type'):
        res._e_op_func(42)

def test_qsc_r2_grad_prev_bosonic_unsupported_raises_s5_20():
    """_grad_prev_bosonic raises for an unsupported exponent type."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    H = sigmaz() * 0.5
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    orig_type = solver.ados.exponents[0].type
    try:
        solver.ados.exponents[0].type = 'X'
        he_n = tuple((1 if i == 0 else 0 for i in range(len(solver.ados.dims))))
        with pytest.raises(ValueError, match='Unsupported type'):
            solver._grad_prev_bosonic(he_n, 0)
    finally:
        solver.ados.exponents[0].type = orig_type

def test_qsc_r2_calculate_rhs_structure_s5_21():
    """_calculate_rhs must produce a QobjEvo with the correct dims."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rhs = solver._calculate_rhs()
    assert isinstance(rhs, QobjEvo)
    n = solver._sup_shape * solver._n_ados
    assert rhs.dims == [[n], [n]]

def test_qsc_r2_heomsolver_invalid_H_raises_s5_22():
    """HEOMSolver raises TypeError for a non-Qobj Hamiltonian."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    with pytest.raises(TypeError, match='Hamiltonian'):
        HEOMSolver('not a Qobj', bath=bath, max_depth=2)

def test_qsc_r2_heomsolver_liouvillian_input_s5_23():
    """HEOMSolver accepts a Liouvillian (superoperator) as H."""
    from qutip.core.superoperator import liouvillian
    H = sigmaz() * 0.5
    L = liouvillian(H)
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(L, bath=bath, max_depth=2)
    assert solver._sys_shape == 2
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]), dims=[[2], [2]])
    tlist = np.linspace(0.0, 0.1, 3)
    res = solver.run(rho0, tlist)
    assert abs(res.states[-1].tr() - 1.0) < 1e-06

def test_qsc_r2_steady_state_mkl_path_s5_24():
    """steady_state with use_mkl=True must match use_mkl=False."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, lam=0.05, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rho_no_mkl, _ = solver.steady_state(use_mkl=False)
    rho_mkl, _ = solver.steady_state(use_mkl=True)
    np.testing.assert_allclose(rho_mkl.full(), rho_no_mkl.full(), rtol=1e-06, atol=1e-06)

def test_qsc_r2_result_store_state_s5_25():
    """_store_state must append rho and ado_state when store_ados is True."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2, options={'store_ados': True, 'store_states': True})
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]), dims=[[2], [2]])
    tlist = np.linspace(0.0, 0.1, 3)
    res = solver.run(rho0, tlist)
    assert len(res.states) == len(tlist)
    assert len(res.ado_states) == len(tlist)
    assert res._pre_copy(res.states[0]) is res.states[0]

def test_qsc_r2_restore_state_structure_s5_26():
    """_restore_state must produce a HierarchyADOsState with correct rho."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    n = solver._sys_shape
    n_ados = solver._n_ados
    rng = np.random.default_rng(5)
    flat = rng.normal(size=n * n * n_ados) + 1j * rng.normal(size=n * n * n_ados)
    from qutip.core import data as _data
    state = _data.create(flat)
    restored = solver._restore_state(state)
    assert isinstance(restored, HierarchyADOsState)
    expected_rho = flat[:n * n].reshape((n, n), order='F')
    np.testing.assert_allclose(restored.rho.full(), expected_rho, rtol=1e-10, atol=1e-10)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s6(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s6(H=None, Q=None, max_depth=2, **bath_kwargs):
    if H is None:
        H = sigmaz() * 0.5
    if Q is None:
        Q = sigmax()
    bath = _make_bosonic_bath_s6(Q, **bath_kwargs)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_qsc_r2_grad_prev_bosonic_type_I_complex_phase_s6_1():
    """_grad_prev_bosonic for type I must include the imaginary phase factor."""
    Q = sigmax()
    bath = BosonicBath(Q, [0.3], [0.5], [0.4 + 0.3j], [-0.2])
    H = sigmaz() * 0.5
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    k = next((i for i, e in enumerate(solver.ados.exponents) if e.type == BathExponent.types.I))
    he_n = tuple((1 if i == k else 0 for i in range(len(solver.ados.dims))))
    op = solver._grad_prev_bosonic(he_n, k)
    from qutip.core.superoperator import spre, spost
    Qk = solver.ados.exponents[k].Q
    pre_plus_post = (spre(Qk).data + spost(Qk).data).to_array()
    expected = -1j * he_n[k] * 1j * solver.ados.ck[k] * pre_plus_post
    np.testing.assert_allclose(op.to_array(), expected, rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(op.to_array().imag)) > 1e-06
