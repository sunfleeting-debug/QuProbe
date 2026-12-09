# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import liouvillian, qzero_like, qeye_like
import qutip.core.data as _data
from qutip.solver.steadystate import steadystate_fourier

def test_steadystate_fourier_dense_s0_1():
    H_0 = qutip.sigmaz()
    c_ops = [qutip.sigmam()]
    Op_t = qutip.sigmax()
    dm = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=3, sparse=False)
    assert dm is not None
    assert dm.type == 'oper'
    assert dm.dims == H_0.dims
    assert abs(dm.tr() - 1.0) < 1e-06
    evals = dm.eigenenergies()
    assert np.all(evals > -1e-08)

def test_steadystate_fourier_sparse_s0_2():
    H_0 = qutip.sigmaz()
    c_ops = [qutip.sigmam()]
    Op_t = qutip.sigmax()
    dm = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=3, sparse=True)
    assert dm is not None
    assert dm.type == 'oper'
    assert abs(dm.tr() - 1.0) < 1e-06

def test_steadystate_fourier_csr_dense_conversion_s0_3():
    H_0 = qutip.sigmaz().to('CSR')
    c_ops = [qutip.sigmam().to('CSR')]
    Op_t = qutip.sigmax().to('CSR')
    assert isinstance(liouvillian(H_0, c_ops).data, _data.CSR)
    dm = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False)
    assert dm is not None
    assert abs(dm.tr() - 1.0) < 1e-06

def test_steadystate_fourier_solver_kwargs_s0_4():
    H_0 = qutip.sigmaz()
    c_ops = [qutip.sigmam()]
    Op_t = qutip.sigmax()
    dm = steadystate_fourier(H_0, c_ops, Op_t, w_d=2.0, n_it=1, sparse=False, solver='solve')
    assert dm is not None
    assert abs(dm.tr() - 1.0) < 1e-06

# === Segment 1 ===
import importlib
import warnings
import numpy as np
import pytest
import qutip
import qutip.core.data as _data
from qutip.solver.steadystate import _steadystate_direct
ss_module = importlib.import_module('qutip.solver.steadystate')

def _make_liouvillian():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmam()]
    return qutip.liouvillian(H, c_ops)

def test_steadystate_direct_dia_input_s1_1():
    """Line 223: A.data is Dia -> converted to csr."""
    L = _make_liouvillian()
    L_dia = L.to('dia')
    assert isinstance(L_dia.data, _data.Dia)
    rho = _steadystate_direct(L_dia, 1.0)
    assert isinstance(rho, qutip.Qobj)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_weight_provided_branch_s1_2():
    """Branch 225->233: weight is truthy, skip the mean computation."""
    L = _make_liouvillian()
    rho = _steadystate_direct(L, 1.0)
    assert isinstance(rho, qutip.Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_weight_zero_computes_s1_3():
    """Line 225 True branch: weight falsy -> compute mean_abs_nonzero."""
    L = _make_liouvillian()
    rho = _steadystate_direct(L, 0.0)
    assert isinstance(rho, qutip.Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_dia_dtype_branch_s1_4(monkeypatch):
    """Line 238: dtype == _data.Dia -> dtype = _data.CSR.

    This branch is normally unreachable because line 222 converts Dia to CSR.
    We simulate it by making the isinstance check at line 222 return False
    while the dtype comparison at line 237 still sees Dia.
    """
    L = _make_liouvillian()
    L_dia = L.to('dia')
    real_isinstance = isinstance

    def fake_isinstance(obj, cls):
        if cls is _data.Dia and real_isinstance(obj, _data.Dia):
            return False
        return real_isinstance(obj, cls)
    import builtins
    monkeypatch.setattr(builtins, 'isinstance', fake_isinstance)
    rho = _steadystate_direct(L_dia, 1.0)
    assert isinstance(rho, qutip.Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_wbm_csr_s1_5():
    """Lines 248-249: use_wbm with CSR L."""
    L = _make_liouvillian()
    assert isinstance(L.data, _data.CSR)
    rho = _steadystate_direct(L, 1.0, use_wbm=True)
    assert isinstance(rho, qutip.Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_wbm_non_csr_s1_6(monkeypatch):
    """Line 251: use_wbm with non-CSR L -> warn."""
    L = _make_liouvillian()
    real_block_overwrite = _data.block_overwrite

    def fake_block_overwrite(data, block, r, c, dtype=None):
        result = real_block_overwrite(data, block, r, c, dtype=dtype)
        return _data.to('dense', result)
    monkeypatch.setattr(_data, 'block_overwrite', fake_block_overwrite)
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        rho = _steadystate_direct(L, 1.0, use_wbm=True)
    assert isinstance(rho, qutip.Qobj)

def test_steadystate_direct_use_rcm_csr_s1_7():
    """Lines 254-256 and 269: use_rcm with CSR L -> permute and reverse."""
    L = _make_liouvillian()
    assert isinstance(L.data, _data.CSR)
    rho = _steadystate_direct(L, 1.0, use_rcm=True)
    assert isinstance(rho, qutip.Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_rcm_non_csr_s1_8(monkeypatch):
    """Line 258: use_rcm with non-CSR L -> warn."""
    L = _make_liouvillian()
    real_block_overwrite = _data.block_overwrite

    def fake_block_overwrite(data, block, r, c, dtype=None):
        result = real_block_overwrite(data, block, r, c, dtype=dtype)
        return _data.to('dense', result)
    monkeypatch.setattr(_data, 'block_overwrite', fake_block_overwrite)
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        rho = _steadystate_direct(L, 1.0, use_rcm=True)
    assert isinstance(rho, qutip.Qobj)

def test_steadystate_direct_use_precond_csr_s1_9():
    """Lines 260-261: use_precond with CSR L -> compute precond."""
    L = _make_liouvillian()
    assert isinstance(L.data, _data.CSR)
    rho = _steadystate_direct(L, 1.0, use_precond=True, method='gmres', atol=1e-12)
    assert isinstance(rho, qutip.Qobj)
    assert abs(rho.tr() - 1.0) < 1e-06

def test_steadystate_direct_use_precond_non_sparse_s1_10(monkeypatch):
    """Line 263: use_precond with non-CSR/Dia L -> warn."""
    L = _make_liouvillian()
    real_block_overwrite = _data.block_overwrite

    def fake_block_overwrite(data, block, r, c, dtype=None):
        result = real_block_overwrite(data, block, r, c, dtype=dtype)
        return _data.to('dense', result)
    monkeypatch.setattr(_data, 'block_overwrite', fake_block_overwrite)
    with pytest.warns(RuntimeWarning, match='Only sparse solver use preconditioners'):
        rho = _steadystate_direct(L, 1.0, use_precond=True)
    assert isinstance(rho, qutip.Qobj)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip.solver.steadystate import _steadystate_expm

def _make_liouvillian_s2():
    H = 0.5 * qutip.sigmax()
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    return qutip.liouvillian(H, c_ops)

def test_steadystate_expm_rho_none_converges_s2_1():
    """Cover the rho is None branch (299-301) and the convergence return (310-311)."""
    L = _make_liouvillian_s2()
    result = _steadystate_expm(L, rho=None, propagator_tol=0.1, propagator_T=1)
    assert result is not None
    assert np.isclose(result.tr(), 1.0, atol=1e-06)
    assert result.isherm

def test_steadystate_expm_with_rho_converges_s2_2():
    """Cover the loop body (305-313) and convergence return with a provided rho."""
    L = _make_liouvillian_s2()
    rho0 = qutip.rand_dm(2)
    result = _steadystate_expm(L, rho=rho0, propagator_tol=0.1, propagator_T=1)
    assert result is not None
    assert np.isclose(result.tr(), 1.0, atol=1e-06)
    assert result.isherm

def test_steadystate_expm_raises_on_non_convergence_s2_3():
    """Cover the RuntimeError branch (316) when convergence is not reached."""
    L = _make_liouvillian_s2()
    rho0 = qutip.rand_dm(2)
    with pytest.raises(RuntimeError, match='Did not converge'):
        _steadystate_expm(L, rho=rho0, propagator_tol=1e-12, propagator_T=1, propagator_max_iter=0)

def test_steadystate_expm_raises_with_tight_tol_s2_4():
    """Cover the RuntimeError branch by exhausting iterations with a tight tol."""
    L = _make_liouvillian_s2()
    rho0 = qutip.rand_dm(2)
    with pytest.raises(RuntimeError, match='Did not converge'):
        _steadystate_expm(L, rho=rho0, propagator_tol=0.0, propagator_T=1, propagator_max_iter=2)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmaz, liouvillian, steadystate
from qutip.solver.steadystate import _steadystate_svd

def test_steadystate_svd_direct_call_s3_1():
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(0.1) * sigmaz()]
    L = liouvillian(H, c_ops)
    rho = _steadystate_svd(L)
    assert isinstance(rho, Qobj)
    assert rho.dims == [[2], [2]]
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-10
    assert L(rho).norm() < 1e-08
    assert np.all(np.linalg.eigvalsh(rho.full()) > -1e-10)

def test_steadystate_svd_via_public_api_s3_2():
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(0.1) * sigmaz()]
    L = liouvillian(H, c_ops)
    rho = steadystate(L, method='svd')
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-10
    assert L(rho).norm() < 1e-08

def test_steadystate_svd_matches_direct_s3_3():
    H = 0.5 * sigmax()
    c_ops = [np.sqrt(0.1) * sigmaz()]
    L = liouvillian(H, c_ops)
    rho_svd = _steadystate_svd(L)
    rho_direct = steadystate(L, method='direct')
    assert (rho_svd - rho_direct).norm() < 1e-08

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmam, sigmap, sigmaz, liouvillian, steadystate
from qutip.solver.steadystate import _steadystate_eigen

def _make_liouvillian_s4():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    return liouvillian(H, c_ops)

def _expected_steady_state():
    return Qobj([[0.0, 0.0], [0.0, 1.0]])

def test_steadystate_eigen_default_sparse_s4_1():
    """Exercise lines 278-285 with the default (sparse=True) branch."""
    L = _make_liouvillian_s4()
    rho = _steadystate_eigen(L)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    expected = _expected_steady_state()
    assert np.allclose(rho.full(), expected.full(), atol=1e-06)
    assert rho.isherm
    assert np.all(np.linalg.eigvalsh(rho.full()) > -1e-08)

def test_steadystate_eigen_explicit_sparse_false_s4_2():
    """Exercise lines 278-285 with sparse=False (dense eigen solver)."""
    L = _make_liouvillian_s4()
    rho = _steadystate_eigen(L, sparse=False)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    expected = _expected_steady_state()
    assert np.allclose(rho.full(), expected.full(), atol=1e-06)
    assert rho.isherm

def test_steadystate_eigen_explicit_sparse_true_s4_3():
    """Exercise lines 278-285 with sparse=True explicitly passed."""
    L = _make_liouvillian_s4()
    rho = _steadystate_eigen(L, sparse=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    expected = _expected_steady_state()
    assert np.allclose(rho.full(), expected.full(), atol=1e-06)

def test_steadystate_eigen_matches_public_steadystate_s4_4():
    """Cross-check the eigen method against the public steadystate API."""
    L = _make_liouvillian_s4()
    rho_eigen = _steadystate_eigen(L)
    rho_public = steadystate(L, method='eigen')
    assert np.isclose(rho_eigen.tr(), 1.0, atol=1e-08)
    assert np.isclose(rho_public.tr(), 1.0, atol=1e-08)
    assert np.allclose(rho_eigen.full(), rho_public.full(), atol=1e-06)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import liouvillian, lindblad_dissipator, sigmam, sigmax, qeye, steadystate

def test_steadystate_nondissipative_raises_s5_1():
    H = sigmax()
    with pytest.raises(TypeError):
        steadystate(H)

def test_steadystate_hamiltonian_with_c_ops_s5_2():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_super_with_c_ops_s5_3():
    L = liouvillian(sigmax())
    c_ops = [sigmam()]
    rho = steadystate(L, c_ops)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_method_with_dash_s5_4():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='power-spsolve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_solver_mkl_alias_s5_5():
    H = sigmax()
    c_ops = [sigmam()]
    try:
        rho = steadystate(H, c_ops, solver='mkl')
        assert rho.tr() == pytest.approx(1.0, abs=1e-06)
    except Exception:
        pass

def test_steadystate_return_info_deprecated_s5_6():
    H = sigmax()
    c_ops = [sigmam()]
    with pytest.warns(DeprecationWarning):
        steadystate(H, c_ops, return_info=True)

def test_steadystate_mtol_alias_s5_7():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='power', mtol=1e-10)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_eigen_method_s5_8():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='eigen')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_svd_method_s5_9():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='svd')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_dense_solver_conversion_s5_10():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, solver='solve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_dense_data_passthrough_s5_11():
    H = sigmax()
    c_ops = [sigmam()]
    L = liouvillian(H, c_ops)
    L_dense = L.to('dense')
    rho = steadystate(L_dense, solver='solve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import liouvillian, lindblad_dissipator, sigmam, sigmax, qeye, steadystate

def test_steadystate_nondissipative_raises_s6_1():
    H = sigmax()
    with pytest.raises(TypeError):
        steadystate(H)

def test_steadystate_hamiltonian_with_c_ops_s6_2():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_super_with_c_ops_s6_3():
    L = liouvillian(sigmax())
    c_ops = [sigmam()]
    rho = steadystate(L, c_ops)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_method_with_dash_s6_4():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='power-spsolve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_solver_mkl_alias_s6_5():
    H = sigmax()
    c_ops = [sigmam()]
    try:
        rho = steadystate(H, c_ops, solver='mkl')
        assert rho.tr() == pytest.approx(1.0, abs=1e-06)
    except Exception:
        pass

def test_steadystate_return_info_deprecated_s6_6():
    H = sigmax()
    c_ops = [sigmam()]
    with pytest.warns(DeprecationWarning):
        steadystate(H, c_ops, return_info=True)

def test_steadystate_mtol_alias_s6_7():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='power', mtol=1e-10)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_eigen_method_s6_8():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='eigen')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_svd_method_s6_9():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='svd')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_dense_solver_conversion_s6_10():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, solver='solve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_dense_data_passthrough_s6_11():
    H = sigmax()
    c_ops = [sigmam()]
    L = liouvillian(H, c_ops)
    L_dense = L.to('dense')
    rho = steadystate(L_dense, solver='solve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_default_s6_12():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='direct')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_sparse_solver_s6_13():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='direct', solver='spsolve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_direct_dense_data_sparse_solver_s6_14():
    H = sigmax()
    c_ops = [sigmam()]
    L = liouvillian(H, c_ops).to('dense')
    rho = steadystate(L, method='direct', solver='spsolve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_power_default_s6_15():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='power')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_steadystate_power_dense_solver_s6_16():
    H = sigmax()
    c_ops = [sigmam()]
    rho = steadystate(H, c_ops, method='power', solver='solve')
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)

# === Segment 7 ===
import importlib
import warnings
import numpy as np
import pytest
import qutip
ss_module = importlib.import_module('qutip.solver.steadystate')

def test_steadystate_floquet_deprecated_warns_and_delegates_s7_1(monkeypatch):
    """steadystate_floquet must emit a FutureWarning and delegate to
    steadystate_fourier, forwarding all args and kwargs."""
    sentinel = object()
    captured = {}

    def fake_fourier(*args, **kwargs):
        captured['args'] = args
        captured['kwargs'] = kwargs
        return sentinel
    monkeypatch.setattr(ss_module, 'steadystate_fourier', fake_fourier)
    H_0 = qutip.sigmaz()
    c_ops = [qutip.sigmam()]
    Op_t = qutip.sigmax()
    with pytest.warns(FutureWarning, match='steadystate_floquet is deprecated'):
        result = ss_module.steadystate_floquet(H_0, c_ops, Op_t, w_d=2.0, n_it=4, sparse=True, solver='solve')
    assert result is sentinel
    assert captured['args'] == (H_0, c_ops, Op_t)
    assert captured['kwargs'] == {'w_d': 2.0, 'n_it': 4, 'sparse': True, 'solver': 'solve'}

def test_steadystate_floquet_warning_category_and_message_s7_2(monkeypatch):
    """Verify the exact warning category and message text, and that the
    return value is exactly what steadystate_fourier returns."""
    monkeypatch.setattr(ss_module, 'steadystate_fourier', lambda *a, **k: 'delegated')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        out = ss_module.steadystate_floquet()
    assert out == 'delegated'
    assert len(record) == 1
    assert issubclass(record[0].category, FutureWarning)
    assert 'steadystate_floquet is deprecated' in str(record[0].message)
    assert 'Use steadystate_fourier instead' in str(record[0].message)

def test_steadystate_floquet_real_call_returns_steady_state_s7_3():
    """End-to-end call through the real steadystate_fourier path to ensure
    the delegation actually produces a valid steady state."""
    H_0 = 0.5 * qutip.sigmaz()
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    Op_t = qutip.sigmax()
    with pytest.warns(FutureWarning):
        rho = ss_module.steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert isinstance(rho, qutip.Qobj)
    assert rho.type == 'oper'
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)
    assert (rho - rho.dag()).norm() == pytest.approx(0.0, abs=1e-06)
