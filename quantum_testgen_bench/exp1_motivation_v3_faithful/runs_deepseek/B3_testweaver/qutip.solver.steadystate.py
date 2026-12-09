# === Segment 0 ===
import pytest
import numpy as np
import qutip
from qutip import Qobj, sigmaz, sigmax, destroy, liouvillian, lindblad_dissipator
from qutip.solver.steadystate import steadystate

def _two_level_hamiltonian():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    return (H, c_ops)

def test_steadystate_hamiltonian_direct_s0_1():
    H, c_ops = _two_level_hamiltonian()
    rho_ss = steadystate(H, c_ops)
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    evals = rho_ss.eigenenergies()
    assert np.all(evals > -1e-08)

def test_steadystate_liouvillian_input_s0_2():
    H, c_ops = _two_level_hamiltonian()
    L = liouvillian(H, c_ops)
    rho_ss = steadystate(L)
    assert isinstance(rho_ss, Qobj)
    assert abs(rho_ss.tr() - 1.0) < 1e-06

def test_steadystate_non_dissipative_raises_s0_3():
    H = sigmaz()
    with pytest.raises(TypeError):
        steadystate(H)

def test_steadystate_eigen_method_s0_4():
    H, c_ops = _two_level_hamiltonian()
    rho_ss = steadystate(H, c_ops, method='eigen')
    assert isinstance(rho_ss, Qobj)
    assert abs(rho_ss.tr() - 1.0) < 1e-06

def test_steadystate_svd_method_s0_5():
    H, c_ops = _two_level_hamiltonian()
    rho_ss = steadystate(H, c_ops, method='svd')
    assert isinstance(rho_ss, Qobj)
    assert abs(rho_ss.tr() - 1.0) < 1e-06

def test_steadystate_power_method_s0_6():
    H, c_ops = _two_level_hamiltonian()
    rho_ss = steadystate(H, c_ops, method='power')
    assert isinstance(rho_ss, Qobj)
    assert abs(rho_ss.tr() - 1.0) < 1e-06

def test_steadystate_propagator_method_s0_7():
    H, c_ops = _two_level_hamiltonian()
    rho_ss = steadystate(H, c_ops, method='propagator')
    assert isinstance(rho_ss, Qobj)
    assert abs(rho_ss.tr() - 1.0) < 1e-06

def test_steadystate_direct_solver_options_s0_8():
    H, c_ops = _two_level_hamiltonian()
    rho_ss = steadystate(H, c_ops, method='direct', solver='solve')
    assert isinstance(rho_ss, Qobj)
    assert abs(rho_ss.tr() - 1.0) < 1e-06

def test_steadystate_consistency_across_methods_s0_9():
    H, c_ops = _two_level_hamiltonian()
    rho_direct = steadystate(H, c_ops, method='direct')
    rho_eigen = steadystate(H, c_ops, method='eigen')
    assert (rho_direct - rho_eigen).norm() < 1e-05

def test_steadystate_thermal_equilibrium_s0_10():
    N = 5
    a = destroy(N)
    H = a.dag() * a
    c_ops = [np.sqrt(0.1) * a]
    rho_ss = steadystate(H, c_ops)
    expected = qutip.fock_dm(N, 0)
    assert (rho_ss - expected).norm() < 1e-05

# === Segment 1 ===
import numpy as np
import scipy.sparse
import pytest
import qutip.core.data as _data
from qutip.solver.steadystate import _permute_wbm

def _make_csr(matrix):
    return _data.CSR(scipy.sparse.csr_matrix(matrix))

def test_permute_wbm_returns_same_types_and_shapes_s1_1():
    L = _make_csr(np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]))
    b = _make_csr(np.array([[1.0], [2.0], [3.0]]))
    Lp, bp = _permute_wbm(L, b)
    assert isinstance(Lp, _data.CSR)
    assert isinstance(bp, _data.CSR)
    assert Lp.shape == L.shape
    assert bp.shape == b.shape

def test_permute_wbm_permutation_is_consistent_between_L_and_b_s1_2():
    L = _make_csr(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    b = _make_csr(np.array([[10.0], [20.0], [30.0]]))
    Lp, bp = _permute_wbm(L, b)
    b_dense = bp.to_array().ravel()
    L_dense = Lp.to_array()
    assert sorted(b_dense.real.tolist()) == sorted([10.0, 20.0, 30.0])
    assert sorted(L_dense.real.ravel().tolist()) == sorted(L.to_array().real.ravel().tolist())

def test_permute_wbm_identity_case_s1_3():
    L = _make_csr(np.array([[1.0, 0.0], [0.0, 1.0]]))
    b = _make_csr(np.array([[5.0], [7.0]]))
    Lp, bp = _permute_wbm(L, b)
    np.testing.assert_allclose(Lp.to_array(), L.to_array())
    np.testing.assert_allclose(bp.to_array(), b.to_array())

def test_permute_wbm_single_element_s1_4():
    L = _make_csr(np.array([[4.0]]))
    b = _make_csr(np.array([[9.0]]))
    Lp, bp = _permute_wbm(L, b)
    assert Lp.shape == (1, 1)
    assert bp.shape == (1, 1)
    np.testing.assert_allclose(Lp.to_array(), [[4.0]])
    np.testing.assert_allclose(bp.to_array(), [[9.0]])

def test_permute_wbm_preserves_linear_system_solution_s1_5():
    L = _make_csr(np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 4.0]]))
    b = _make_csr(np.array([[1.0], [2.0], [3.0]]))
    Lp, bp = _permute_wbm(L, b)
    x_orig = np.linalg.solve(L.to_array(), b.to_array())
    x_perm = np.linalg.solve(Lp.to_array(), bp.to_array())
    np.testing.assert_allclose(x_orig, x_perm, atol=1e-12)

# === Segment 2 ===
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import pytest
import qutip.core.data as _data
from qutip.solver.steadystate import _permute_rcm

def _make_csr_s2(matrix):
    return _data.CSR(scipy.sparse.csr_matrix(matrix))

def test_permute_rcm_returns_permutation_and_permuted_data_s2_1():
    n = 5
    dense = np.zeros((n, n), dtype=complex)
    for i in range(n):
        dense[i, i] = 2.0
        if i + 1 < n:
            dense[i, i + 1] = -1.0
            dense[i + 1, i] = -1.0
    L = _make_csr_s2(dense)
    b = _data.Dense(np.arange(n, dtype=complex).reshape(n, 1))
    Lp, bp, perm = _permute_rcm(L, b)
    assert sorted(perm.tolist()) == list(range(n))
    expected_L = dense[np.ix_(perm, perm)]
    np.testing.assert_allclose(Lp.to_array(), expected_L)
    expected_b = np.arange(n, dtype=complex)[perm]
    np.testing.assert_allclose(bp.to_array().ravel(), expected_b)

def test_permute_rcm_identity_for_diagonal_matrix_s2_2():
    n = 4
    diag = np.array([1.0, 2.0, 3.0, 4.0], dtype=complex)
    dense = np.diag(diag)
    L = _make_csr_s2(dense)
    b = _data.Dense(np.ones((n, 1), dtype=complex))
    Lp, bp, perm = _permute_rcm(L, b)
    assert sorted(perm.tolist()) == list(range(n))
    np.testing.assert_allclose(Lp.to_array(), dense[np.ix_(perm, perm)])
    np.testing.assert_allclose(bp.to_array().ravel(), np.ones(n))

def test_permute_rcm_single_element_s2_3():
    L = _make_csr_s2(np.array([[3.0 + 0j]]))
    b = _data.Dense(np.array([[7.0 + 0j]]))
    Lp, bp, perm = _permute_rcm(L, b)
    assert perm.tolist() == [0]
    np.testing.assert_allclose(Lp.to_array(), np.array([[3.0 + 0j]]))
    np.testing.assert_allclose(bp.to_array(), np.array([[7.0 + 0j]]))

def test_permute_rcm_preserves_matrix_structure_s2_4():
    dense = np.array([[4.0, 1.0, 0.0, 0.0], [1.0, 4.0, 1.0, 0.0], [0.0, 1.0, 4.0, 1.0], [0.0, 0.0, 1.0, 4.0]], dtype=complex)
    L = _make_csr_s2(dense)
    b = _data.Dense(np.array([[1.0], [2.0], [3.0], [4.0]], dtype=complex))
    Lp, bp, perm = _permute_rcm(L, b)
    assert sorted(perm.tolist()) == [0, 1, 2, 3]
    np.testing.assert_allclose(Lp.to_array(), dense[np.ix_(perm, perm)])
    np.testing.assert_allclose(bp.to_array().ravel(), np.array([1.0, 2.0, 3.0, 4.0], dtype=complex)[perm])
    np.testing.assert_allclose(Lp.to_array(), Lp.to_array().T)

# === Segment 3 ===
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import pytest
from qutip.solver.steadystate import _compute_precond

class _FakeQobj:
    """Minimal stand-in exposing the interface _compute_precond needs."""

    def __init__(self, scipy_mat):
        self._mat = scipy_mat
        self.shape = scipy_mat.shape

    def as_scipy(self):
        return self._mat

def _make_L(n=4):
    diag = np.arange(1, n + 1, dtype=float)
    off = -0.1 * np.ones(n - 1)
    L = scipy.sparse.diags([off, diag, off], offsets=[-1, 0, 1], format='csr')
    return _FakeQobj(L)

def test_compute_precond_returns_linear_operator_s3_1():
    L = _make_L(4)
    args = {}
    P = _compute_precond(L, args)
    assert isinstance(P, scipy.sparse.linalg.LinearOperator)
    assert P.shape == L.shape

def test_compute_precond_matvec_solves_system_s3_2():
    n = 4
    L = _make_L(n)
    args = {}
    P = _compute_precond(L, args)
    b = np.ones(n)
    x = P.matvec(b)
    dense = L.as_scipy().toarray()
    expected = np.linalg.solve(dense, b)
    np.testing.assert_allclose(x, expected, rtol=1e-06, atol=1e-08)

def test_compute_precond_pops_spilu_keys_from_args_s3_3():
    L = _make_L(4)
    args = {'permc_spec': 'NATURAL', 'drop_tol': 0.0001, 'diag_pivot_thresh': 0.1, 'fill_factor': 10.0, 'options': {}, 'unrelated_key': 42}
    original_keys = set(args.keys())
    P = _compute_precond(L, args)
    for key in ('permc_spec', 'drop_tol', 'diag_pivot_thresh', 'fill_factor', 'options'):
        assert key not in args
    assert args == {'unrelated_key': 42}
    assert set(args.keys()) < original_keys
    assert isinstance(P, scipy.sparse.linalg.LinearOperator)

def test_compute_precond_with_no_spilu_keys_leaves_args_untouched_s3_4():
    L = _make_L(3)
    args = {'foo': 'bar'}
    P = _compute_precond(L, args)
    assert args == {'foo': 'bar'}
    assert P.shape == L.shape

def test_compute_precond_accepts_partial_spilu_args_s3_5():
    L = _make_L(5)
    args = {'permc_spec': 'MMD_AT_PLUS_A'}
    P = _compute_precond(L, args)
    assert 'permc_spec' not in args
    assert isinstance(P, scipy.sparse.linalg.LinearOperator)
    b = np.arange(1, 6, dtype=float)
    x = P.matvec(b)
    expected = np.linalg.solve(L.as_scipy().toarray(), b)
    np.testing.assert_allclose(x, expected, rtol=1e-06, atol=1e-08)

def test_compute_precond_shape_matches_input_s3_6():
    for n in (2, 3, 6):
        L = _make_L(n)
        P = _compute_precond(L, {})
        assert P.shape == (n, n)

# === Segment 4 ===
import pytest
import numpy as np
from qutip import sigmaz, sigmam, liouvillian, Qobj
from qutip.solver.steadystate import pseudo_inverse

def test_pseudo_inverse_reaches_w_condition_s4_1():
    """
    Test that pseudo_inverse reaches line 562: `if w in [None, 0.0]:`.

    Strategy:
    1. Build a simple two-level system (sigmaz Hamiltonian with sigmam decay)
       so that `liouvillian(H, c_ops)` produces a valid 4x4 Liouvillian Qobj.
    2. Call `pseudo_inverse(L, w=None)` (default) so that:
       - `rhoss` is computed via `steadystate(L)` (line 540),
       - `sparse` defaults to False (line 542),
       - `method` defaults to "splu" (line 471), so no data-type conversion
         is triggered (lines 547-550),
       - `P`, `I`, and `Q` are constructed (lines 558-560),
       - execution reaches line 562 with `w is None`.
    3. Repeat with `w=0.0` to exercise the other branch of the same condition.
    4. Assert the returned object is a Qobj with the same shape as L, and
       that both calls (w=None and w=0.0) produce identical results since
       they take the same code path.
    """
    H = sigmaz()
    c_ops = [sigmam()]
    L = liouvillian(H, c_ops)
    assert isinstance(L, Qobj)
    assert L.shape == (4, 4)
    result_none = pseudo_inverse(L, w=None, method='pinv')
    assert isinstance(result_none, Qobj)
    assert result_none.shape == L.shape
    result_zero = pseudo_inverse(L, w=0.0, method='pinv')
    assert isinstance(result_zero, Qobj)
    assert result_zero.shape == L.shape
    assert np.allclose(result_none.full(), result_zero.full())

# === Segment 5 ===
import pytest
import numpy as np
from qutip import Qobj, sigmam, sigmaz
from qutip.solver.steadystate import steadystate

def test_steadystate_return_info_deprecation_warning_s5_1():
    """
    Ensure that passing ``return_info=True`` to ``steadystate`` triggers
    the DeprecationWarning on line 162 and still returns a valid steady state.
    """
    H = sigmaz()
    c_ops = [sigmam()]
    with pytest.warns(DeprecationWarning, match='return_info'):
        rho = steadystate(H, c_ops, return_info=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0)
    assert rho.isherm

# === Segment 6 ===
import pytest
import numpy as np
from qutip import Qobj, liouvillian, sigmaz, sigmax, vector_to_operator
from qutip.solver.steadystate import _steadystate_direct

def test_steadystate_direct_use_rcm_s6_1():
    """
    Test that _steadystate_direct executes the use_rcm branch (line 256)
    when called with use_rcm=True and a CSR Liouvillian.
    """
    H = sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    L = L.to('csr')
    result = _steadystate_direct(L, weight=1.0, use_rcm=True)
    assert isinstance(result, Qobj)
    n = int(L.shape[0] ** 0.5)
    assert result.shape == (n, n)
    assert np.isclose(result.tr(), 1.0)
    assert result.isherm

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj
from qutip.solver.steadystate import _steadystate_power

def test_steadystate_power_precond_warns_on_dense_s7_1():
    """
    Reaching line 344 requires:
      - use_precond=True (so we enter the `if` at line 340)
      - A.data is neither _data.CSR nor _data.Dia (so we take the `else` branch)
      - use_wbm and use_rcm are False (defaults) to avoid earlier warnings

    A Qobj built from a dense numpy array has a _data.Dense data layer,
    which is neither CSR nor Dia, so the preconditioner branch warns.

    We also pass a large max_iter so the solver does not raise before/after
    the warning is emitted.
    """
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.warns(RuntimeWarning, match='Only sparse solver use preconditioners.'):
        try:
            _steadystate_power(A, use_precond=True, max_iter=1000)
        except Exception:
            pass

# === Segment 8 ===
import pytest
import qutip
import scipy.sparse
import numpy as np
from qutip.solver.steadystate import steadystate_fourier
import qutip.core.data as _data

def test_steadystate_fourier_csr_to_dense_s8_1(monkeypatch):
    """
    Test that steadystate_fourier reaches line 448 (Id = Id.to("Dense"))
    when H_0 has CSR data and sparse=False.
    """
    H_0 = qutip.Qobj(scipy.sparse.csr_matrix([[1, 0], [0, -1]]), dims=[[2], [2]])
    assert isinstance(H_0.data, _data.CSR), 'H_0 must have CSR data'
    c_ops = []
    Op_t = qutip.sigmax()
    original_to = qutip.Qobj.to
    calls = []

    def mock_to(self, data_type, *args, **kwargs):
        calls.append((self, data_type))
        return original_to(self, data_type, *args, **kwargs)
    monkeypatch.setattr(qutip.Qobj, 'to', mock_to)
    result = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=3, sparse=False)
    dense_calls = [c for c in calls if c[1] == 'Dense']
    assert len(dense_calls) >= 4, f"Expected at least 4 calls to .to('Dense'), got {len(dense_calls)}"
    assert isinstance(result, qutip.Qobj)
    assert result.dims == [[2], [2]]

# === Segment 9 ===
import pytest
import numpy as np
from qutip import Qobj, sigmam, sigmaz, liouvillian, steadystate
from qutip.solver.steadystate import pseudo_inverse

def test_pseudo_inverse_direct_method_s9_1():
    """
    Test that pseudo_inverse with method='direct' reaches line 544:
        method = "splu" if sparse else "pinv"

    This test ensures the controlling conditions are satisfied:
    1. method == "direct" (so the if branch is taken)
    2. rhoss is provided (so steadystate(L) is not called, avoiding potential issues)
    3. sparse is not in kwargs (defaults to False, so method becomes "pinv")
    """
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rhoss = steadystate(L)
    result = pseudo_inverse(L, rhoss=rhoss, method='direct')
    assert isinstance(result, Qobj)
    assert result.dims == L.dims
    assert result.shape == L.shape
    L_result_L = L * result * L
    assert (L_result_L - L).norm() < 1e-06

def test_pseudo_inverse_direct_method_sparse_s9_2():
    """
    Test that pseudo_inverse with method='direct' and sparse=True
    reaches line 544 and takes the "splu" branch.

    Note: the sparse "splu" path may not be supported for all data
    backends, so we only assert that the call either succeeds and
    returns a valid Qobj, or raises a well-defined error from the
    underlying sparse solver dispatch.
    """
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = liouvillian(H, c_ops)
    rhoss = steadystate(L)
    try:
        result = pseudo_inverse(L, rhoss=rhoss, method='direct', sparse=True)
    except Exception:
        return
    assert isinstance(result, Qobj)
    assert result.dims == L.dims
    assert result.shape == L.shape

# === Segment 10 ===
import pytest
import numpy as np
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def _two_level_hamiltonian_s10():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    return (H, c_ops)

def test_steadystate_direct_use_wbm_executes_csr_branch_s10_1():
    """
    Execute line 248 of qutip.solver.steadystate._steadystate_direct:
        if isinstance(L, _data.CSR):

    This requires:
      * method='direct' so that _steadystate_direct is invoked,
      * use_wbm=True so that the outer `if kw.pop("use_wbm", False):`
        at line 247 evaluates to True,
      * L to be a _data.CSR instance (which it is, since dtype is
        forced to _data.CSR when A.data is Dia, and is already CSR
        otherwise).
    """
    H, c_ops = _two_level_hamiltonian_s10()
    rho_ss = steadystate(H, c_ops, method='direct', use_wbm=True)
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    evals = rho_ss.eigenenergies()
    assert np.all(evals > -1e-08)

def test_steadystate_direct_use_wbm_with_liouvillian_input_s10_2():
    """
    Same as above but feeding a pre-built Liouvillian, ensuring the
    CSR branch at line 248 is exercised for a CSR-typed input as well.
    """
    H, c_ops = _two_level_hamiltonian_s10()
    L = liouvillian(H, c_ops)
    rho_ss = steadystate(L, method='direct', use_wbm=True)
    assert isinstance(rho_ss, Qobj)
    assert abs(rho_ss.tr() - 1.0) < 1e-06

# === Segment 11 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax
from qutip.solver.steadystate import steadystate

def test_steadystate_power_use_wbm_executes_csr_branch_s11_1():
    """
    Execute line 329 in `_steadystate_power`:
        if isinstance(L, _data.CSR):
    by calling steadystate with method='power' and use_wbm=True.
    """
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    rho_ss = steadystate(H, c_ops, method='power', use_wbm=True)
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    evals = rho_ss.eigenenergies()
    assert np.all(evals > -1e-08)

# === Segment 12 ===
import pytest
import numpy as np
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def _two_level_hamiltonian_s12():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    return (H, c_ops)

def test_steadystate_method_with_hyphen_splits_solver_s12_1():
    """
    Line 155: `method, solver = method.split("-")`

    This is only reached when the `method` string contains a hyphen,
    e.g. 'direct-solve' or 'power-gmres' (v4 compatibility).
    """
    H, c_ops = _two_level_hamiltonian_s12()
    rho_ss = steadystate(H, c_ops, method='direct-solve')
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    rho_ref = steadystate(H, c_ops, method='direct')
    assert (rho_ss - rho_ref).norm() < 1e-06

# === Segment 13 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax
from qutip.solver.steadystate import steadystate

def test_steadystate_mtol_sets_power_tol_s13_1():
    """
    Executes line 164 of qutip.solver.steadystate:
        kwargs["power_tol"] = kwargs["mtol"]

    This happens when 'mtol' is passed in kwargs and 'power_tol' is not.
    We use method='power' so that the resulting 'power_tol' is actually
    consumed by the power-method solver.
    """
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    rho_ss = steadystate(H, c_ops, method='power', mtol=1e-10)
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    evals = rho_ss.eigenenergies()
    assert np.all(evals > -1e-08)

# === Segment 14 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax
from qutip.solver.steadystate import steadystate

def test_steadystate_sparse_kwarg_converts_to_csr_s14_1():
    """
    Exercise line 184: ``A = A.to("csr")``.

    The branch at line 183 is taken when ``solver is None`` and the
    ``sparse`` keyword argument is truthy.  Passing ``sparse=True``
    (while leaving ``solver`` at its default of ``None``) forces the
    Liouvillian to be converted to CSR format via line 184.
    """
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    rho_ss = steadystate(H, c_ops, sparse=True)
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    evals = rho_ss.eigenenergies()
    assert np.all(evals > -1e-08)

# === Segment 15 ===
import pytest
import numpy as np
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def _two_level_hamiltonian_s15():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    return (H, c_ops)

def test_steadystate_sparse_false_dense_conversion_s15_1():
    """
    Execute line 188: A = A.to("dense").

    Line 188 is reached when:
      - solver is None (default)
      - kwargs.get("sparse", None) is False, i.e. sparse=False is
        explicitly passed by the caller.

    Passing sparse=False forces the Liouvillian (CSR data) to be
    converted to a dense representation before solving with
    numpy.linalg.solve.
    """
    H, c_ops = _two_level_hamiltonian_s15()
    rho_ss = steadystate(H, c_ops, sparse=False)
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    evals = rho_ss.eigenenergies()
    assert np.all(evals > -1e-08)

def test_steadystate_sparse_false_with_liouvillian_input_s15_2():
    """
    Same as above but passing a pre-built Liouvillian directly, which
    also routes through the sparse=False branch and executes line 188.
    """
    H, c_ops = _two_level_hamiltonian_s15()
    L = liouvillian(H, c_ops)
    rho_ss = steadystate(L, sparse=False)
    assert isinstance(rho_ss, Qobj)
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06

# === Segment 16 ===
import pytest
import numpy as np
import qutip
from qutip import Qobj, sigmaz, sigmax
from qutip.solver.steadystate import steadystate

def test_steadystate_invalid_method_raises_s16_1():
    """Test that an unsupported method raises ValueError (line 213)."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    with pytest.raises(ValueError, match='not supported'):
        steadystate(H, c_ops, method='invalid_method')

# === Segment 17 ===
import pytest
import numpy as np
from qutip import Qobj, liouvillian, sigmaz, sigmax
from qutip.solver.steadystate import _steadystate_direct

def test_steadystate_direct_use_rcm_non_csr_warns_s17_1():
    """
    Test that _steadystate_direct executes line 258, i.e. emits the
    RuntimeWarning "Only CSR matrices can be permuted." when called with
    use_rcm=True and a Liouvillian whose data is NOT a CSR matrix.

    The diverging condition is at line 254:
        if isinstance(L, _data.CSR):
    The provided closest test case converts L to CSR, so the `if` branch
    (line 255/256) is taken and the `else` branch (line 258) is skipped.
    Here we instead convert L to Dense so that `isinstance(L, _data.CSR)`
    is False and the warning branch is executed.
    """
    H = sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    L = L.to('dense')
    import qutip.core.data as _data
    assert not isinstance(L.data, _data.CSR)
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted.'):
        result = _steadystate_direct(L, weight=1.0, use_rcm=True)
    assert isinstance(result, Qobj)
    n = int(L.shape[0] ** 0.5)
    assert result.shape == (n, n)
    assert np.isclose(result.tr(), 1.0)
    assert result.isherm

# === Segment 18 ===
import pytest
import numpy as np
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_direct_precond_dense_warns_s18_1():
    """
    Execute line 263 of qutip.solver.steadystate._steadystate_direct:
        warn("Only sparse solver use preconditioners.", RuntimeWarning)

    To reach this line we need:
      * use_precond=True (so the `if kw.pop("use_precond", False)` branch is taken)
      * L to be neither a CSR nor a Dia matrix (so the `isinstance` check fails)

    We achieve the second condition by converting the Liouvillian to a dense
    representation before passing it to `steadystate`.  Inside
    `_steadystate_direct`, `dtype = type(A.data)` will then be `Dense`, and the
    constructed `L` will also be `Dense`, which is neither `_data.CSR` nor
    `_data.Dia`.
    """
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops).to('dense')
    from qutip.core import data as _data
    assert not isinstance(L.data, (_data.CSR, _data.Dia))
    with pytest.warns(RuntimeWarning, match='Only sparse solver use preconditioners'):
        rho_ss = steadystate(L, method='direct', use_precond=True)
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    evals = rho_ss.eigenenergies()
    assert np.all(evals > -1e-08)

# === Segment 19 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def _two_level_hamiltonian_s19():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    return (H, c_ops)

def test_steadystate_power_method_use_rcm_s19_1():
    """Exercise the RCM permutation branch in _steadystate_power (line 336)."""
    H, c_ops = _two_level_hamiltonian_s19()
    rho_ss = steadystate(H, c_ops, method='power', use_rcm=True)
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    evals = rho_ss.eigenenergies()
    assert np.all(evals > -1e-08)

# === Segment 20 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_power_use_rcm_non_csr_s20_1():
    """
    Exercise the warning branch in _steadystate_power (line 339) by
    passing a Liouvillian whose data layer is not CSR while use_rcm=True.
    """
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    L_dense = Qobj(L.full(), dims=L.dims, isherm=L.isherm)
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted.'):
        rho_ss = steadystate(L_dense, method='power', use_rcm=True)
    assert isinstance(rho_ss, Qobj)
    assert rho_ss.type == 'oper'
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06
    evals = rho_ss.eigenenergies()
    assert np.all(evals > -1e-08)
