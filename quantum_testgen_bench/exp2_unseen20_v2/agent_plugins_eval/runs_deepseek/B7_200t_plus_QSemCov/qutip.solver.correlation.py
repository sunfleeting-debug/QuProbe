# === Segment 0 ===
"""Tests for qutip.solver.correlation."""
import numpy as np
import pytest
import qutip as qt
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
import qutip.solver.correlation as corr

@pytest.fixture(scope='module')
def osc():
    """A small truncated harmonic oscillator with coherent state."""
    N = 8
    a = qt.destroy(N)
    alpha = 0.5
    coh = qt.coherent(N, alpha)
    omega = 1.2
    H = omega * a.dag() * a
    kappa = 0.3
    c_ops = [np.sqrt(kappa) * a]
    return {'N': N, 'a': a, 'alpha': alpha, 'coh': coh, 'omega': omega, 'H': H, 'kappa': kappa, 'c_ops': c_ops}

@pytest.fixture(scope='module')
def tls():
    """Driven two-level system with spontaneous emission."""
    sx = qt.sigmax()
    sp = qt.sigmap()
    sm = qt.sigmam()
    Omega = 1.0
    gamma = 0.5
    H = 0.5 * Omega * sx
    c_ops = [np.sqrt(gamma) * sm]
    rho_ss = qt.steadystate(H, c_ops)
    return {'sx': sx, 'sp': sp, 'sm': sm, 'H': H, 'c_ops': c_ops, 'rho_ss': rho_ss}

def test_all_exports_s0_1():
    expected = {'correlation_3op', 'correlation_2op_1t', 'correlation_2op_2t', 'correlation_3op_1t', 'correlation_3op_2t', 'coherence_function_g1', 'coherence_function_g2'}
    assert set(corr.__all__) == expected
    for name in expected:
        assert hasattr(corr, name)

class TestCorrelation2op1t:

    def test_free_oscillator_analytic(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        omega, alpha = (osc['omega'], osc['alpha'])
        taus = np.array([0.0, 0.3, 0.8, 1.5])
        corr_val = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        expected = abs(alpha) ** 2 * np.exp(1j * omega * taus)
        np.testing.assert_allclose(corr_val, expected, atol=1e-06)

    def test_reverse_returns_complex_conjugate_for_stationary(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        taus = np.linspace(0, 1.5, 6)
        fwd = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        rev = correlation_2op_1t(H, coh, taus, [], a.dag(), a, reverse=True)
        np.testing.assert_allclose(rev, np.conj(fwd), atol=1e-06)

    def test_damped_oscillator_analytic(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        c_ops, omega, kappa, alpha = (osc['c_ops'], osc['omega'], osc['kappa'], osc['alpha'])
        taus = np.array([0.0, 0.5, 1.0, 2.0])
        corr_val = correlation_2op_1t(H, coh, taus, c_ops, a.dag(), a)
        expected = abs(alpha) ** 2 * np.exp(-(kappa / 2) * taus + 1j * omega * taus)
        np.testing.assert_allclose(corr_val, expected, atol=1e-05)

    def test_two_level_decay(self):
        a = qt.destroy(2)
        gamma = 0.7
        H = 0 * qt.sigmaz()
        c_ops = [np.sqrt(gamma) * a]
        excited = qt.basis(2, 1)
        taus = np.array([0.0, 0.5, 1.0, 2.0])
        corr_val = correlation_2op_1t(H, excited, taus, c_ops, a.dag(), a)
        np.testing.assert_allclose(corr_val, np.exp(-gamma * taus / 2), atol=1e-06)

    def test_ket_and_density_matrix_consistent(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        taus = np.array([0.0, 0.4, 1.1])
        r_ket = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        r_dm = correlation_2op_1t(H, coh.proj(), taus, [], a.dag(), a)
        np.testing.assert_allclose(r_ket, r_dm, atol=1e-07)

    def test_state0_none_uses_steady_state(self, tls):
        H, c_ops, rho_ss = (tls['H'], tls['c_ops'], tls['rho_ss'])
        sp, sm = (tls['sp'], tls['sm'])
        taus = np.array([0.0, 0.3, 0.7, 1.5])
        r_none = correlation_2op_1t(H, None, taus, c_ops, sp, sm)
        r_rho = correlation_2op_1t(H, rho_ss, taus, c_ops, sp, sm)
        np.testing.assert_allclose(r_none, r_rho, atol=1e-06)

    def test_N_validates_tau_zero_invariant(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        r = correlation_2op_1t(H, coh, [0.0], c_ops, a.dag(), a)
        assert np.isclose(r[0], qt.expect(a.dag() * a, coh.proj()), atol=1e-06)

    def test_tau_zero_invariant_general_operators(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        A = a.dag() * a
        B = a + a.dag()
        expected = qt.expect(A * B, coh.proj())
        for reverse in (False, True):
            r = correlation_2op_1t(H, coh, [0.0], c_ops, A, B, reverse=reverse)
            assert np.isclose(r[0], expected, atol=1e-06)

    def test_solver_es_matches_me_diag(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taus = np.array([0.0, 0.4, 1.0])
        r_es = correlation_2op_1t(H, coh, taus, c_ops, a.dag(), a, solver='es')
        r_me = correlation_2op_1t(H, coh, taus, c_ops, a.dag(), a, solver='me', options={'method': 'diag'})
        np.testing.assert_allclose(r_es, r_me, atol=0.0001)

    def test_time_dependent_hamiltonian_args(self, osc):
        a, coh, c_ops = (osc['a'], osc['coh'], osc['c_ops'])
        omega = osc['omega']
        H_td = [a.dag() * a, 'w']
        taus = np.array([0.0, 0.5, 1.0])
        r_static = correlation_2op_1t(omega * a.dag() * a, coh, taus, c_ops, a.dag(), a)
        r_td = correlation_2op_1t(H_td, coh, taus, c_ops, a.dag(), a, args={'w': omega})
        np.testing.assert_allclose(r_td, r_static, atol=1e-06)
        r_wrong = correlation_2op_1t(H_td, coh, taus, c_ops, a.dag(), a, args={'w': -omega})
        assert not np.allclose(r_wrong, r_static)

    def test_qobjevo_inputs(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        taus = np.array([0.0, 0.3])
        r_plain = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        r_evo = correlation_2op_1t(qt.QobjEvo(H), coh, taus, [], qt.QobjEvo(a.dag()), qt.QobjEvo(a))
        np.testing.assert_allclose(r_evo, r_plain, atol=1e-06)

    def test_operator_scaling(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        taus = np.array([0.0, 0.4])
        r = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        r_scaled = correlation_2op_1t(H, coh, taus, [], 2 * a.dag(), 3 * a)
        np.testing.assert_allclose(r_scaled, 6 * r, atol=1e-06)

    def test_taulist_accepts_list(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        r_list = correlation_2op_1t(H, coh, [0.0, 0.5], [], a.dag(), a)
        r_arr = correlation_2op_1t(H, coh, np.array([0.0, 0.5]), [], a.dag(), a)
        np.testing.assert_allclose(r_list, r_arr, atol=1e-09)

    def test_empty_taulist(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        r = correlation_2op_1t(H, coh, [], [], a.dag(), a)
        assert np.asarray(r).shape == (0,)

    def test_solver_mc_raises(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
            correlation_2op_1t(H, coh, [0.0], [], a.dag(), a, solver='mc')

    def test_invalid_map_raises(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        with pytest.raises(KeyError):
            correlation_2op_2t(H, coh, [0.0], [0.0], [], a.dag(), a, map='not_a_map')

class TestCorrelation2op2t:

    def test_free_oscillator_rows(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        omega, alpha = (osc['omega'], osc['alpha'])
        tlist = np.array([0.0, 0.5, 1.0])
        taulist = np.array([0.0, 0.3, 0.8])
        corr_mat = correlation_2op_2t(H, coh, tlist, taulist, [], a.dag(), a)
        assert corr_mat.shape == (3, 3)
        expected_row = abs(alpha) ** 2 * np.exp(1j * omega * taulist)
        np.testing.assert_allclose(corr_mat, np.tile(expected_row, (3, 1)), atol=1e-06)

    def test_row0_equals_1t(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taulist = np.array([0.0, 0.3, 0.9])
        corr_mat = correlation_2op_2t(H, coh, [0.0], taulist, c_ops, a.dag(), a)
        one_t = correlation_2op_1t(H, coh, taulist, c_ops, a.dag(), a)
        np.testing.assert_allclose(corr_mat[0], one_t, atol=1e-06)

    def test_reverse_2t(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3])
        fwd = correlation_2op_2t(H, coh, tlist, taulist, [], a.dag(), a)
        rev = correlation_2op_2t(H, coh, tlist, taulist, [], a.dag(), a, reverse=True)
        np.testing.assert_allclose(rev, np.conj(fwd), atol=1e-06)

    def test_tlist_none_defaults_to_zero(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        taulist = np.array([0.0, 0.4])
        out = correlation_2op_2t(H, coh, None, taulist, [], a.dag(), a)
        assert out.shape == (1, 2)
        expected = correlation_2op_1t(H, coh, taulist, [], a.dag(), a)
        np.testing.assert_allclose(out[0], expected, atol=1e-06)

    def test_state0_none_steady_state(self, tls):
        H, c_ops, rho_ss = (tls['H'], tls['c_ops'], tls['rho_ss'])
        sp, sm = (tls['sp'], tls['sm'])
        tlist = np.array([0.0, 0.3])
        taulist = np.array([0.0, 0.4])
        out_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, sp, sm)
        out_rho = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, sp, sm)
        np.testing.assert_allclose(out_none, out_rho, atol=1e-06)
        np.testing.assert_allclose(out_none[0], out_none[1], atol=1e-06)

    def test_nonstationary_rows_differ_and_manual_row(self, tls):
        H, c_ops, sp, sm = (tls['H'], tls['c_ops'], tls['sp'], tls['sm'])
        psi = qt.basis(2, 0)
        tlist = np.array([0.0, 0.4, 1.0])
        taulist = np.array([0.0, 0.3, 0.8])
        out = correlation_2op_2t(H, psi, tlist, taulist, c_ops, sp, sm)
        assert not np.allclose(out[0], out[1])
        assert not np.allclose(out[1], out[2])
        rho_t = qt.MESolver(H, c_ops).run(psi, tlist).states[1]
        solver = qt.MESolver(H, c_ops, options={'normalize_output': False, 'progress_bar': False})
        manual = solver.run(sm @ rho_t, taulist + tlist[1], e_ops=[sp]).expect[0]
        np.testing.assert_allclose(out[1], manual, atol=1e-06)

    def test_max_t_plus_tau_zero_padding(self, tls):
        H, c_ops, sp, sm = (tls['H'], tls['c_ops'], tls['sp'], tls['sm'])
        psi = qt.basis(2, 0)
        tlist = np.array([0.0, 0.4, 1.0])
        taulist = np.array([0.0, 0.3, 0.8])
        full = correlation_2op_2t(H, psi, tlist, taulist, c_ops, sp, sm)
        truncated = correlation_2op_2t(H, psi, tlist, taulist, c_ops, sp, sm, max_t_plus_tau=0.9)
        np.testing.assert_allclose(truncated[0], full[0], atol=1e-12)
        np.testing.assert_allclose(truncated[1, :2], full[1, :2], atol=1e-12)
        assert truncated[1, 2] == 0
        assert np.all(truncated[2] == 0)

    def test_max_t_plus_tau_boundary_inclusive(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        taulist = np.array([0.0, 0.5, 1.0])
        out = correlation_2op_2t(H, coh, [0.5], taulist, [], a.dag(), a, max_t_plus_tau=1.0)
        assert out[0, 0] != 0
        assert out[0, 1] != 0
        assert out[0, 2] == 0

    def test_max_t_plus_tau_all_skipped(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        out = correlation_2op_2t(H, coh, [0.5], [0.0, 0.5, 1.0], [], a.dag(), a, max_t_plus_tau=0.4)
        assert np.all(out == 0)

    @pytest.mark.parametrize('map_name', ['serial', 'serial_map'])
    def test_serial_map_alias(self, osc, map_name):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        taulist = np.array([0.0, 0.3])
        out = correlation_2op_2t(H, coh, [0.0, 0.4], taulist, [], a.dag(), a, map=map_name)
        expected = correlation_2op_2t(H, coh, [0.0, 0.4], taulist, [], a.dag(), a, map='serial')
        np.testing.assert_allclose(out, expected, atol=1e-09)

    def test_map_kw_forwarded(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        out = correlation_2op_2t(H, coh, [0.0], [0.0, 0.3], [], a.dag(), a, map='serial', map_kw={'num_cpus': 1})
        assert out.shape == (1, 2)

class TestCorrelation3op1t:

    def test_free_oscillator_analytic(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        omega, alpha = (osc['omega'], osc['alpha'])
        taus = np.array([0.0, 0.4, 1.2])
        out = correlation_3op_1t(H, coh, taus, [], None, a.dag(), a)
        expected = abs(alpha) ** 2 * np.exp(1j * omega * taus)
        np.testing.assert_allclose(out, expected, atol=1e-06)

    def test_none_and_one_identity_equivalence(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taus = np.array([0.0, 0.3, 0.8])
        out_none = correlation_3op_1t(H, coh, taus, c_ops, None, a.dag(), a)
        out_one = correlation_3op_1t(H, coh, taus, c_ops, 1, a.dag(), a)
        out_eye = correlation_3op_1t(H, coh, taus, c_ops, qt.qeye(osc['N']), a.dag(), a)
        np.testing.assert_allclose(out_none, out_one, atol=1e-09)
        np.testing.assert_allclose(out_none, out_eye, atol=1e-09)

    def test_tau_zero_is_expectation(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        A, B, C = (a, a.dag() * a, a.dag())
        out = correlation_3op_1t(H, coh, [0.0], c_ops, A, B, C)
        expected = qt.expect(A * B * C, coh.proj())
        assert np.isclose(out[0], expected, atol=1e-06)

    def test_photon_number_correlation(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        taus = np.array([0.0, 0.4, 1.0])
        out = correlation_3op_1t(H, coh, taus, [], None, a.dag() * a, None)
        expected = abs(osc['alpha']) ** 2 * np.ones_like(taus, dtype=complex)
        np.testing.assert_allclose(out, expected, atol=1e-05)

    def test_state0_none(self, tls):
        H, c_ops, rho_ss = (tls['H'], tls['c_ops'], tls['rho_ss'])
        sp, sm = (tls['sp'], tls['sm'])
        taus = np.array([0.0, 0.3, 0.9])
        out_none = correlation_3op_1t(H, None, taus, c_ops, None, sp, sm)
        out_rho = correlation_3op_1t(H, rho_ss, taus, c_ops, None, sp, sm)
        np.testing.assert_allclose(out_none, out_rho, atol=1e-06)

    def test_matches_2op_1t_and_reverse(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taus = np.array([0.0, 0.4, 0.9])
        r2 = correlation_2op_1t(H, coh, taus, c_ops, a.dag(), a)
        r3 = correlation_3op_1t(H, coh, taus, c_ops, 1, a.dag(), a)
        np.testing.assert_allclose(r2, r3, atol=1e-06)
        r2_rev = correlation_2op_1t(H, coh, taus, c_ops, a.dag(), a, reverse=True)
        r3_rev = correlation_3op_1t(H, coh, taus, c_ops, a.dag(), a, 1)
        np.testing.assert_allclose(r2_rev, r3_rev, atol=1e-06)

    def test_es_solver(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taus = np.array([0.0, 0.4])
        out_me = correlation_3op_1t(H, coh, taus, c_ops, None, a.dag(), a)
        out_es = correlation_3op_1t(H, coh, taus, c_ops, None, a.dag(), a, solver='es')
        np.testing.assert_allclose(out_me, out_es, atol=0.0001)

    def test_ket_input(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taus = np.array([0.0, 0.5])
        out_ket = correlation_3op_1t(H, coh, taus, c_ops, None, a.dag(), a)
        out_dm = correlation_3op_1t(H, coh.proj(), taus, c_ops, None, a.dag(), a)
        np.testing.assert_allclose(out_ket, out_dm, atol=1e-07)

class TestCorrelation3op2t:

    def test_matches_2op_2t(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3, 0.9])
        out2 = correlation_2op_2t(H, coh, tlist, taulist, c_ops, a.dag(), a)
        out3 = correlation_3op_2t(H, coh, tlist, taulist, c_ops, 1, a.dag(), a)
        np.testing.assert_allclose(out2, out3, atol=1e-06)

    def test_tlist_none_defaults_to_zero(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        taulist = np.array([0.0, 0.3])
        out = correlation_3op_2t(H, coh, None, taulist, [], None, a.dag(), a)
        assert out.shape == (1, 2)
        expected = correlation_3op_1t(H, coh, taulist, [], None, a.dag(), a)
        np.testing.assert_allclose(out[0], expected, atol=1e-06)

    def test_state0_none_and_max_t_plus_tau(self, tls):
        H, c_ops = (tls['H'], tls['c_ops'])
        sp, sm = (tls['sp'], tls['sm'])
        tlist = np.array([0.0, 0.5])
        taulist = np.array([0.0, 0.4, 0.8])
        out_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, sp.dag(), sp, sm)
        out_max = correlation_3op_2t(H, None, tlist, taulist, c_ops, sp.dag(), sp, sm, max_t_plus_tau=0.7)
        np.testing.assert_allclose(out_max[0, :2], out_none[0, :2], atol=1e-12)
        assert out_max[0, 2] == 0
        np.testing.assert_allclose(out_max[1, 0], out_none[1, 0], atol=1e-12)
        assert np.all(out_max[1, 1:] == 0)

    def test_custom_map_receives_tasks(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        captured = {}

        def recording_map(fn, tasks, task_args, progress_bar=False, progress_bar_kwargs=None, map_kw=None):
            captured['n_tasks'] = len(tasks)
            captured['map_kw'] = map_kw
            return [fn(task, *task_args) for task in tasks]
        import qutip.solver.parallel as par
        old = par._maps.get('_test_record_map')
        par._maps['_test_record_map'] = recording_map
        try:
            out = correlation_3op_2t(H, coh, [0.0], [0.0, 0.3], c_ops, None, a.dag(), a, map='_test_record_map', map_kw={'foo': 'bar'})
        finally:
            if old is None:
                par._maps.pop('_test_record_map', None)
            else:
                par._maps['_test_record_map'] = old
        assert captured['n_tasks'] == 1
        assert captured['map_kw'] == {'foo': 'bar'}
        assert out.shape == (1, 2)

class TestCoherenceFunctions:

    def test_g1_coherent_state(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        omega = osc['omega']
        taus = np.array([0.0, 0.3, 0.8])
        g1, G1 = coherence_function_g1(H, coh, taus, [], a)
        np.testing.assert_allclose(g1, np.exp(1j * omega * taus), atol=1e-06)
        np.testing.assert_allclose(G1, abs(osc['alpha']) ** 2 * np.exp(1j * omega * taus), atol=1e-06)

    def test_g1_damped_coherent_normalization(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        alpha, kappa, omega = (osc['alpha'], osc['kappa'], osc['omega'])
        taus = np.array([0.0, 0.4, 1.2])
        g1, G1 = coherence_function_g1(H, coh, taus, c_ops, a)
        expected_G1 = abs(alpha) ** 2 * np.exp(-(kappa / 2) * taus + 1j * omega * taus)
        np.testing.assert_allclose(G1, expected_G1, atol=1e-05)
        solver = qt.MESolver(H, c_ops)
        n = solver.run(coh, taus, e_ops=[a.dag() * a]).expect[0]
        np.testing.assert_allclose(g1, G1 / n[0], atol=1e-06)

    def test_g1_two_level_decay(self, tls):
        H, c_ops, sp = (tls['H'], tls['c_ops'], tls['sp'])
        taus = np.array([0.0, 0.2, 0.6, 1.0])
        g1_exc, G1_exc = coherence_function_g1(H, None, taus, c_ops, sp)
        solver = qt.MESolver(H, c_ops)
        n = solver.run(tls['rho_ss'], taus, e_ops=[sp.dag() * sp]).expect[0]
        np.testing.assert_allclose(g1_exc, G1_exc / n[0], atol=1e-06)
        assert np.isclose(g1_exc[0], 1.0, atol=1e-06)

    def test_g1_None_matches_steady_state(self, tls):
        H, c_ops, sp, rho_ss = (tls['H'], tls['c_ops'], tls['sp'], tls['rho_ss'])
        taus = np.array([0.0, 0.3, 0.8])
        g1_none, G1_none = coherence_function_g1(H, None, taus, c_ops, sp)
        g1_rho, G1_rho = coherence_function_g1(H, rho_ss, taus, c_ops, sp)
        np.testing.assert_allclose(g1_none, g1_rho, atol=1e-06)
        np.testing.assert_allclose(G1_none, G1_rho, atol=1e-06)

    def test_g1_steady_state_relation(self, tls):
        H, c_ops, sp, rho_ss = (tls['H'], tls['c_ops'], tls['sp'], tls['rho_ss'])
        taus = np.array([0.0, 0.25, 0.5, 1.0])
        g1, G1 = coherence_function_g1(H, rho_ss, taus, c_ops, sp)
        direct = correlation_3op_1t(H, rho_ss, taus, c_ops, None, sp.dag(), sp)
        np.testing.assert_allclose(G1, direct, atol=1e-06)
        n0 = qt.expect(sp.dag() * sp, rho_ss)
        np.testing.assert_allclose(g1, G1 / n0, atol=1e-06)
        np.testing.assert_allclose(g1[0], 1.0, atol=1e-06)

    def test_g1_when_n0_zero_gives_nan(self, tls):
        H, c_ops, sp = (tls['H'], tls['c_ops'], tls['sp'])
        taus = np.array([0.0, 0.5])
        with np.errstate(invalid='ignore', divide='ignore'):
            g1, G1 = coherence_function_g1(H, qt.basis(2, 0), taus, c_ops, sp)
        np.testing.assert_allclose(G1, 0, atol=1e-10)
        assert np.all(np.isnan(g1))

    def test_g1_es_and_diag_options(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taus = np.array([0.0, 0.4])
        g1_me, G1_me = coherence_function_g1(H, coh, taus, c_ops, a)
        g1_es, G1_es = coherence_function_g1(H, coh, taus, c_ops, a, solver='es')
        g1_diag, G1_diag = coherence_function_g1(H, coh, taus, c_ops, a, options={'method': 'diag'})
        np.testing.assert_allclose(G1_es, G1_me, atol=0.0001)
        np.testing.assert_allclose(G1_diag, G1_me, atol=0.0001)
        np.testing.assert_allclose(g1_es, g1_me, atol=0.0001)

    def test_g2_coherent_state_ones(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taus = np.array([0.0, 0.4, 1.0])
        g2, G2 = coherence_function_g2(H, coh, taus, c_ops, a)
        np.testing.assert_allclose(g2, np.ones_like(taus), atol=0.0001)
        np.testing.assert_allclose(G2[0], abs(osc['alpha']) ** 4, atol=1e-05)

    def test_g2_fock_two(self, osc):
        a, H = (osc['a'], osc['H'])
        taus = np.array([0.0, 0.4, 1.0])
        psi2 = qt.fock(osc['N'], 2)
        g2, G2 = coherence_function_g2(H, psi2, taus, osc['c_ops'], a)
        assert np.isclose(g2[0], 0.5, atol=1e-05)
        assert np.isclose(G2[0], 2.0, atol=1e-05)
        solver = qt.MESolver(H, osc['c_ops'])
        n = solver.run(psi2, taus, e_ops=[a.dag() * a]).expect[0]
        np.testing.assert_allclose(g2, G2 / (n[0] * n), atol=1e-05)

    def test_g2_fock_one_zero(self, osc):
        a = osc['a']
        H = 0 * a.dag() * a
        taus = np.array([0.0, 0.5])
        g2, G2 = coherence_function_g2(H, qt.fock(osc['N'], 1), taus, osc['c_ops'], a)
        np.testing.assert_allclose(G2, 0, atol=1e-08)
        np.testing.assert_allclose(g2, 0, atol=1e-08)

    def test_g2_steady_state_relation(self, tls):
        H, c_ops, sp, rho_ss = (tls['H'], tls['c_ops'], tls['sp'], tls['rho_ss'])
        taus = np.array([0.0, 0.25, 0.5, 1.0])
        g2, G2 = coherence_function_g2(H, rho_ss, taus, c_ops, sp)
        direct = correlation_3op_1t(H, rho_ss, taus, c_ops, sp.dag(), sp.dag() * sp, sp)
        np.testing.assert_allclose(G2, direct, atol=1e-06)
        n0 = qt.expect(sp.dag() * sp, rho_ss)
        np.testing.assert_allclose(g2, G2 / (n0 * n0), atol=1e-06)
        assert np.isclose(g2[0], 0.0, atol=1e-06)

    def test_g2_None_matches_steady_state(self, tls):
        H, c_ops, sp, rho_ss = (tls['H'], tls['c_ops'], tls['sp'], tls['rho_ss'])
        taus = np.array([0.0, 0.4])
        g2_none, G2_none = coherence_function_g2(H, None, taus, c_ops, sp)
        g2_rho, G2_rho = coherence_function_g2(H, rho_ss, taus, c_ops, sp)
        np.testing.assert_allclose(g2_none, g2_rho, atol=1e-06)
        np.testing.assert_allclose(G2_none, G2_rho, atol=1e-06)

    def test_g2_es_solver(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taus = np.array([0.0, 0.4])
        g2_me, G2_me = coherence_function_g2(H, coh, taus, c_ops, a)
        g2_es, G2_es = coherence_function_g2(H, coh, taus, c_ops, a, solver='es')
        np.testing.assert_allclose(G2_es, G2_me, atol=0.0001)
        np.testing.assert_allclose(g2_es, g2_me, atol=0.0001)

class TestMakeSolver:

    def test_me_solver(self, osc):
        a, H, c_ops = (osc['a'], osc['H'], osc['c_ops'])
        solver = corr._make_solver(H, c_ops, None, {'progress_bar': False}, 'me')
        assert isinstance(solver, qt.MESolver)
        assert solver.options['progress_bar'] is False

    def test_es_solver_sets_diag_method(self, osc):
        a, H, c_ops = (osc['a'], osc['H'], osc['c_ops'])
        solver = corr._make_solver(H, c_ops, None, {'method': 'zvode'}, 'es')
        assert isinstance(solver, qt.MESolver)
        assert solver.options['method'] == 'diag'

    def test_mc_solver_raises(self, osc):
        a, H, c_ops = (osc['a'], osc['H'], osc['c_ops'])
        with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
            corr._make_solver(H, c_ops, None, None, 'mc')

    def test_time_dependent_hamiltonian_with_args(self, osc):
        a, c_ops = (osc['a'], osc['c_ops'])
        H_td = [a.dag() * a, 'w']
        solver = corr._make_solver(H_td, c_ops, {'w': 1.0}, {'progress_bar': False}, 'me')
        assert isinstance(solver, qt.MESolver)
        assert not solver.rhs.isconstant

    def test_time_dependent_diag_raises(self, osc):
        a, c_ops = (osc['a'], osc['c_ops'])
        H_td = [a.dag() * a, 'w']
        with pytest.raises(ValueError, match='Hamiltonian system must be constant'):
            corr._make_solver(H_td, c_ops, {'w': 1.0}, {'method': 'diag'}, 'me')

    def test_unknown_solver_raises_unbound_local(self, osc):
        a, H, c_ops = (osc['a'], osc['H'], osc['c_ops'])
        with pytest.raises(UnboundLocalError):
            corr._make_solver(H, c_ops, None, None, 'bogus')

class TestCorrelation3op:

    def test_ket_state_converted_to_density_matrix(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        me = qt.MESolver(H, c_ops)
        tlist = np.array([0.0, 0.3])
        taulist = np.array([0.0, 0.3])
        out_ket = correlation_3op(me, coh, tlist, taulist, None, a.dag(), a)
        out_dm = correlation_3op(qt.MESolver(H, c_ops), coh.proj(), tlist, taulist, None, a.dag(), a)
        np.testing.assert_allclose(out_ket, out_dm, atol=1e-07)

    def test_default_operators_all_identity(self, osc):
        H, coh = (osc['H'], osc['coh'])
        me = qt.MESolver(H, [])
        tlist = np.array([0.0, 0.3])
        taulist = np.array([0.0, 0.2])
        out = correlation_3op(me, coh, tlist, taulist)
        np.testing.assert_allclose(out, np.ones((2, 2)), atol=1e-08)

    def test_tau_zero_expectation(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        A, B, C = (a, a.dag() * a, a.dag())
        me = qt.MESolver(H, c_ops)
        out = correlation_3op(me, coh, [0.0], [0.0], A, B, C)
        expected = (B * C * coh.proj() * A).tr()
        assert np.isclose(out[0, 0], expected, atol=1e-06)

    def test_mc_solver_raises_type_error(self, osc):
        a, H, c_ops = (osc['a'], osc['H'], osc['c_ops'])
        mc = qt.MCSolver(H, c_ops)
        with pytest.raises(TypeError, match='Monte Carlo support for correlation was removed'):
            correlation_3op(mc, qt.fock(osc['N'], 2), [0.0], [0.0], None, a.dag(), a)

    def test_heom_solver_raises_type_error(self, osc):
        from qutip.solver.heom import DrudeLorentzBath
        from qutip.solver.heom.bofin_solvers import HEOMSolver
        a, H = (osc['a'], osc['H'])
        bath = DrudeLorentzBath(a.dag() * a, lam=0.05, gamma=0.1, T=0.1, Nk=1)
        heom = HEOMSolver(H, bath, max_depth=1)
        with pytest.raises(TypeError, match='HEOM is not supported by correlation'):
            correlation_3op(heom, qt.fock(osc['N'], 2), [0.0], [0.0], None, a.dag(), a)

    def test_unsupported_solver_raises_type_error(self, osc):
        a = osc['a']
        with pytest.raises(TypeError, match='Only solvers able to evolve density matrices'):
            correlation_3op(object(), qt.fock(osc['N'], 2), [0.0], [0.0], None, a.dag(), a)

    def test_brmesolver_supported(self, osc):
        from qutip.solver.brmesolve import BRSolver
        a, H = (osc['a'], osc['H'])
        env = qt.DrudeLorentzEnvironment(T=0.1, lam=0.05, gamma=0.1)
        br = BRSolver(H, [(a.dag() * a, env)])
        psi = qt.fock(osc['N'], 2)
        out = correlation_3op(br, psi, [0.0], [0.0, 0.2], a, a.dag() * a, a.dag())
        assert out.shape == (1, 2)
        expected_tau0 = (a * (a.dag() * a) * a.dag() * psi.proj()).tr()
        assert np.isclose(out[0, 0], expected_tau0, atol=1e-06)

    def test_solver_options_restored_after_call(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        me = qt.MESolver(H, c_ops)
        before = me.options.copy()
        correlation_3op(me, coh, [0.0, 0.3], [0.0, 0.2], None, a.dag(), a)
        assert me.options == before
        assert me.options['normalize_output'] is True

    def test_solver_options_restored_with_progress_bar(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        me = qt.MESolver(H, c_ops, options={'progress_bar': False})
        correlation_3op(me, coh, [0.0], [0.0, 0.2], None, a.dag(), a)
        assert me.options['progress_bar'] is False
        assert me.options['normalize_output'] is True

    def test_max_t_plus_tau_shape_and_zeros(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        tlist = np.array([0.0, 1.0, 2.0])
        taulist = np.array([0.0, 0.5, 1.0])
        me = qt.MESolver(H, [])
        out = correlation_3op(me, coh, tlist, taulist, None, a.dag(), a, max_t_plus_tau=1.5)
        base_row = correlation_2op_1t(H, coh, taulist, [], a.dag(), a)
        np.testing.assert_allclose(out[0], base_row, atol=1e-05)
        np.testing.assert_allclose(out[1, :2], base_row[:2], atol=1e-05)
        assert out[1, 2] == 0
        assert np.all(out[2] == 0)

class TestInternalHelpers:

    def test_corr_3op_1row_returns_padded_row(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        me = qt.MESolver(H, c_ops, options={'normalize_output': False, 'progress_bar': False})
        B = qt.QobjEvo(a.dag() * a)
        rho_mod = coh.proj()
        tau_shift = np.array([0.0, 0.2])
        row = corr._corr_3op_1row((rho_mod, tau_shift, 2), me, B, 4)
        assert row.shape == (4,)
        assert row.dtype == complex
        direct = me.run(rho_mod, tau_shift, e_ops=B).expect[0]
        np.testing.assert_allclose(row[:2], direct, atol=1e-08)
        assert np.all(row[2:] == 0)

    def test_corr_3op_1row_zero_compute(self, osc):
        a, H, c_ops = (osc['a'], osc['H'], osc['c_ops'])
        me = qt.MESolver(H, c_ops)
        B = qt.QobjEvo(a.dag() * a)
        row = corr._corr_3op_1row((None, np.array([]), 0), me, B, 3)
        assert row.shape == (3,)
        assert row.dtype == complex
        assert np.all(row == 0)

    def test_correlation_3op_dm_forwards_tasks_and_disables_normalization(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        me = qt.MESolver(H, c_ops, options={'progress_bar': False})
        captured = {}

        def custom_map(fn, tasks, task_args, progress_bar=False, progress_bar_kwargs=None, map_kw=None):
            captured['tasks'] = tasks
            captured['progress_bar'] = progress_bar
            captured['progress_bar_kwargs'] = progress_bar_kwargs
            captured['map_kw'] = map_kw
            captured['solver_normalize'] = task_args[0].options['normalize_output']
            captured['solver_progress'] = task_args[0].options['progress_bar']
            return [fn(task, *task_args) for task in tasks]
        eye = qt.QobjEvo(qt.qeye(osc['N']))
        out = corr._correlation_3op_dm(me, qt.fock(osc['N'], 2), [0.0, 0.4], np.array([0.0, 0.2]), eye, qt.QobjEvo(a.dag() * a), eye, map_func=custom_map, map_kw={'any': 1})
        assert out.shape == (2, 2)
        assert out.dtype == complex
        assert len(captured['tasks']) == 2
        np.testing.assert_allclose(captured['tasks'][1][1], np.array([0.4, 0.6]))
        assert captured['tasks'][1][2] == 2
        assert captured['solver_normalize'] is False
        assert captured['solver_progress'] is False
        assert captured['map_kw'] == {'any': 1}
        assert me.options['normalize_output'] is True
        assert me.options['progress_bar'] is False

    def test_correlation_3op_dm_restores_options_on_error(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        me = qt.MESolver(H, c_ops)
        before = me.options.copy()

        def failing_map(*args, **kwargs):
            raise RuntimeError('map failed')
        eye = qt.QobjEvo(qt.qeye(osc['N']))
        with pytest.raises(RuntimeError, match='map failed'):
            corr._correlation_3op_dm(me, coh, [0.0], np.array([0.0]), eye, eye, eye, map_func=failing_map)
        assert me.options == before
        assert me.options['normalize_output'] is True

    def test_correlation_3op_dm_task_shifts_and_truncation(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        me = qt.MESolver(H, c_ops)
        captured = {}

        def custom_map(fn, tasks, task_args, progress_bar=False, progress_bar_kwargs=None, map_kw=None):
            captured['tasks'] = tasks
            return [fn(task, *task_args) for task in tasks]
        eye = qt.QobjEvo(qt.qeye(osc['N']))
        taulist = np.array([0.0, 0.3, 0.7])
        corr._correlation_3op_dm(me, coh, [0.0, 0.5], taulist, eye, eye, eye, max_t_plus_tau=0.8, map_func=custom_map)
        tasks = captured['tasks']
        assert tasks[0][2] == 3
        np.testing.assert_allclose(tasks[0][1], taulist)
        assert tasks[1][2] == 2
        np.testing.assert_allclose(tasks[1][1], taulist[:2] + 0.5)

class TestTwoTimeAnalyticAndConsistency:

    def test_damped_oscillator_two_time_analytic(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        alpha, omega, kappa = (osc['alpha'], osc['omega'], osc['kappa'])
        tlist = np.array([0.0, 0.4, 1.0])
        taulist = np.array([0.0, 0.3, 0.8])
        out = correlation_2op_2t(H, coh, tlist, taulist, c_ops, a.dag(), a)
        expected = abs(alpha) ** 2 * np.exp(-kappa * tlist[:, None]) * np.exp(-kappa * taulist[None, :] / 2 + 1j * omega * taulist[None, :])
        np.testing.assert_allclose(out, expected, atol=1e-05)

    def test_damped_oscillator_two_time_reverse_analytic(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        alpha, omega, kappa = (osc['alpha'], osc['omega'], osc['kappa'])
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3, 0.8])
        out = correlation_2op_2t(H, coh, tlist, taulist, c_ops, a.dag(), a, reverse=True)
        expected = abs(alpha) ** 2 * np.exp(-kappa * tlist[:, None]) * np.exp(-kappa * taulist[None, :] / 2 - 1j * omega * taulist[None, :])
        np.testing.assert_allclose(out, expected, atol=1e-05)

    def test_two_time_reverse_matches_3op_nonstationary(self, tls):
        H, c_ops, sp, sm = (tls['H'], tls['c_ops'], tls['sp'], tls['sm'])
        psi = qt.basis(2, 0)
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3, 0.7])
        rev = correlation_2op_2t(H, psi, tlist, taulist, c_ops, sp, sm, reverse=True)
        three = correlation_3op_2t(H, psi, tlist, taulist, c_ops, sp, sm, 1)
        np.testing.assert_allclose(rev, three, atol=1e-06)

    def test_linearity_in_state0(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taus = np.array([0.0, 0.4, 1.0])
        full = correlation_2op_1t(H, coh.proj(), taus, c_ops, a.dag(), a)
        scaled = correlation_2op_1t(H, 0.25 * coh.proj(), taus, c_ops, a.dag(), a)
        np.testing.assert_allclose(scaled, 0.25 * full, atol=1e-06)

class TestOperatorDefaultsAndOmissions:

    def test_missing_b_operator_uses_identity(self, osc):
        a, H, coh = (osc['a'], osc['H'], osc['coh'])
        me = qt.MESolver(H, [])
        taulist = np.array([0.0, 0.3])
        out = correlation_3op(me, coh, [0.0, 0.4], taulist, a.dag(), None, a)
        np.testing.assert_allclose(out, abs(osc['alpha']) ** 2, atol=1e-05)

    def test_only_identity_operators_gives_one(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        me = qt.MESolver(H, c_ops)
        taulist = np.array([0.0, 0.4])
        out = correlation_3op(me, coh, [0.0], taulist, None, None, None)
        np.testing.assert_allclose(out, 1.0, atol=1e-06)

    def test_operator_none_and_identity_equivalence_2t(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3])
        out_none = correlation_3op_2t(H, coh, tlist, taulist, c_ops, None, a.dag(), a)
        out_one = correlation_3op_2t(H, coh, tlist, taulist, c_ops, 1, a.dag(), a)
        np.testing.assert_allclose(out_none, out_one, atol=1e-09)

    def test_photon_number_only_measurement_1t_2t_rows(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        taulist = np.array([0.0, 0.4, 0.8])
        one_t = correlation_3op_1t(H, coh, taulist, c_ops, None, a.dag() * a, None)
        two_t = correlation_3op_2t(H, coh, [0.0, 0.4], taulist, c_ops, None, a.dag() * a, None)
        np.testing.assert_allclose(two_t[0], one_t, atol=1e-06)
        assert not np.allclose(two_t[1], one_t)

class TestTimeDependentArgsConsistency:

    def test_3op_1t_args(self, osc):
        a, coh, c_ops = (osc['a'], osc['coh'], osc['c_ops'])
        omega = osc['omega']
        taus = np.array([0.0, 0.5, 1.0])
        H_td = [a.dag() * a, 'w']
        static = correlation_3op_1t(omega * a.dag() * a, coh, taus, c_ops, None, a.dag(), a)
        td = correlation_3op_1t(H_td, coh, taus, c_ops, None, a.dag(), a, args={'w': omega})
        np.testing.assert_allclose(td, static, atol=1e-06)

    def test_3op_2t_args(self, osc):
        a, coh, c_ops = (osc['a'], osc['coh'], osc['c_ops'])
        omega = osc['omega']
        tlist = np.array([0.0, 0.4])
        taus = np.array([0.0, 0.3, 0.8])
        H_td = [a.dag() * a, 'w']
        static = correlation_3op_2t(omega * a.dag() * a, coh, tlist, taus, c_ops, None, a.dag(), a)
        td = correlation_3op_2t(H_td, coh, tlist, taus, c_ops, None, a.dag(), a, args={'w': omega})
        np.testing.assert_allclose(td, static, atol=1e-06)

    def test_2op_2t_args(self, osc):
        a, coh, c_ops = (osc['a'], osc['coh'], osc['c_ops'])
        omega = osc['omega']
        tlist = np.array([0.0, 0.4])
        taus = np.array([0.0, 0.3, 0.8])
        H_td = [a.dag() * a, 'w']
        static = correlation_2op_2t(omega * a.dag() * a, coh, tlist, taus, c_ops, a.dag(), a)
        td = correlation_2op_2t(H_td, coh, tlist, taus, c_ops, a.dag(), a, args={'w': omega})
        np.testing.assert_allclose(td, static, atol=1e-06)

    def test_g1_g2_args(self, osc):
        a, coh, c_ops = (osc['a'], osc['coh'], osc['c_ops'])
        omega = osc['omega']
        taus = np.array([0.0, 0.3, 0.8])
        H_td = [a.dag() * a, 'w']
        H_static = omega * a.dag() * a
        g1_s, G1_s = coherence_function_g1(H_static, coh, taus, c_ops, a)
        g1_td, G1_td = coherence_function_g1(H_td, coh, taus, c_ops, a, args={'w': omega})
        np.testing.assert_allclose(g1_td, g1_s, atol=1e-06)
        np.testing.assert_allclose(G1_td, G1_s, atol=1e-06)
        g2_s, G2_s = coherence_function_g2(H_static, coh, taus, c_ops, a)
        g2_td, G2_td = coherence_function_g2(H_td, coh, taus, c_ops, a, args={'w': omega})
        np.testing.assert_allclose(g2_td, g2_s, atol=1e-06)
        np.testing.assert_allclose(G2_td, G2_s, atol=1e-06)

class TestInternalMapForwarding:

    def test_progress_bar_value_forwarded_and_solver_disabled(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        me = qt.MESolver(H, c_ops, options={'progress_bar': 'True-ish'})
        captured = {}

        def custom_map(fn, tasks, task_args, progress_bar=False, progress_bar_kwargs=None, map_kw=None):
            captured['progress_bar'] = progress_bar
            captured['progress_bar_kwargs'] = progress_bar_kwargs
            captured['solver_normalize'] = task_args[0].options['normalize_output']
            captured['solver_progress'] = task_args[0].options['progress_bar']
            return [fn(task, *task_args) for task in tasks]
        eye = qt.QobjEvo(qt.qeye(osc['N']))
        out = corr._correlation_3op_dm(me, coh, np.array([0.0]), np.array([0.0, 0.2]), eye, eye, eye, map_func=custom_map)
        assert out.shape == (1, 2)
        assert captured['progress_bar'] == 'True-ish'
        assert captured['progress_bar_kwargs'] == me.options['progress_kwargs']
        assert captured['solver_normalize'] is False
        assert captured['solver_progress'] is False
        assert me.options['progress_bar'] == 'True-ish'
        assert me.options['normalize_output'] is True

class TestCoherenceExtra:

    def test_g1_tau_zero_is_one_for_nonzero_state(self, tls):
        H, c_ops, sp = (tls['H'], tls['c_ops'], tls['sp'])
        g1, G1 = coherence_function_g1(H, tls['rho_ss'], np.array([0.0, 0.5]), c_ops, sp)
        assert np.isclose(g1[0], 1.0, atol=1e-06)
        assert np.isclose(G1[0], qt.expect(sp.dag() * sp, tls['rho_ss']), atol=1e-06)

    def test_g2_negative_correlation_impossible_sign(self, tls):
        H, c_ops, sp = (tls['H'], tls['c_ops'], tls['sp'])
        _, G2 = coherence_function_g2(H, None, np.array([0.0, 0.3, 0.8]), c_ops, sp)
        assert np.all(np.isreal(G2))
        assert np.all(G2.real >= -1e-08)
        assert np.all(G2[1:].real > 0)

    def test_g1_scalar_tau_raises(self, osc):
        a, H, coh, c_ops = (osc['a'], osc['H'], osc['coh'], osc['c_ops'])
        with pytest.raises(TypeError):
            coherence_function_g1(H, coh, 0.5, c_ops, a)

# === Segment 1 ===
import numpy as np
import pytest
import qutip as qt
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
import qutip.solver.correlation as corr

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return qt.Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return qt.Qobj(rho, dims=[[d], [d]])

def _complex_unitary(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return qt.Qobj(U, dims=[[d], [d]])

def _complex_op(seed=42, d=2):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return qt.Qobj(M, dims=[[d], [d]])

def test_qsc_r1_2op_1t_exact_complex_reference_s1_1():
    """correlation_2op_1t must match explicit textbook formula for complex ops."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.2 + 0.1j], [0.2 - 0.1j, -0.4]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=7, d=d)
    a_op = _complex_op(seed=11, d=d)
    b_op = _complex_op(seed=13, d=d)
    taulist = np.linspace(0.0, 1.0, 6)
    res = correlation_2op_1t(H, rho0, taulist, [], a_op, b_op, solver='me')
    ref = np.zeros(len(taulist), dtype=complex)
    for i, tau in enumerate(taulist):
        U = (-1j * H * tau).expm()
        rho_mod = b_op * rho0
        rho_t = U * rho_mod * U.dag()
        ref[i] = (a_op * rho_t).tr()
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_2op_1t_reverse_flag_s1_2():
    """reverse=True swaps a_op and b_op roles; verify against explicit formula."""
    d = 2
    H = qt.Qobj(np.array([[0.5, 0.1j], [-0.1j, -0.2]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=21, d=d)
    a_op = _complex_op(seed=23, d=d)
    b_op = _complex_op(seed=29, d=d)
    taulist = np.linspace(0.0, 0.8, 5)
    res = correlation_2op_1t(H, rho0, taulist, [], a_op, b_op, solver='me', reverse=True)
    ref = np.zeros(len(taulist), dtype=complex)
    for i, tau in enumerate(taulist):
        U = (-1j * H * tau).expm()
        rho_mod = rho0 * a_op
        rho_t = U * rho_mod * U.dag()
        ref[i] = (b_op * rho_t).tr()
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_2op_1t_steady_state_default_s1_3():
    """state0=None uses steadystate; verify against explicit steady-state formula."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    c_ops = [np.sqrt(0.3) * qt.sigmam()]
    a_op = qt.sigmam()
    b_op = qt.sigmap()
    taulist = np.linspace(0.0, 1.0, 5)
    res = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op, solver='me')
    rho_ss = qt.steadystate(H, c_ops)
    ref = correlation_2op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_2op_2t_exact_complex_reference_s1_4():
    """correlation_2op_2t must match explicit two-time formula."""
    d = 2
    H = qt.Qobj(np.array([[0.4, 0.15 + 0.05j], [0.15 - 0.05j, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=31, d=d)
    a_op = _complex_op(seed=37, d=d)
    b_op = _complex_op(seed=41, d=d)
    tlist = np.array([0.0, 0.3, 0.6])
    taulist = np.array([0.0, 0.2, 0.5])
    res = correlation_2op_2t(H, rho0, tlist, taulist, [], a_op, b_op, solver='me')
    ref = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, t in enumerate(tlist):
        U_t = (-1j * H * t).expm()
        rho_t = U_t * rho0 * U_t.dag()
        for j, tau in enumerate(taulist):
            U_tau = (-1j * H * tau).expm()
            rho_mod = b_op * rho_t
            rho_ev = U_tau * rho_mod * U_tau.dag()
            ref[i, j] = (a_op * rho_ev).tr()
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_2op_2t_max_t_plus_tau_truncation_s1_5():
    """max_t_plus_tau truncates computation; entries beyond cutoff are zero."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=43, d=d)
    a_op = _complex_op(seed=47, d=d)
    b_op = _complex_op(seed=53, d=d)
    tlist = np.array([0.0, 0.5, 1.0])
    taulist = np.array([0.0, 0.3, 0.6, 0.9])
    res = correlation_2op_2t(H, rho0, tlist, taulist, [], a_op, b_op, solver='me', max_t_plus_tau=0.8)
    assert res[1, 2] == 0.0
    assert res[2, 0] == 0.0
    assert abs(res[0, 2]) > 1e-08

def test_qsc_r1_2op_2t_tlist_none_defaults_to_zero_s1_6():
    """tlist=None defaults to [0]; result should match tlist=[0]."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.1j], [-0.1j, -0.2]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=59, d=d)
    a_op = _complex_op(seed=61, d=d)
    b_op = _complex_op(seed=67, d=d)
    taulist = np.array([0.0, 0.4])
    res_none = correlation_2op_2t(H, rho0, None, taulist, [], a_op, b_op, solver='me')
    res_zero = correlation_2op_2t(H, rho0, [0], taulist, [], a_op, b_op, solver='me')
    np.testing.assert_allclose(res_none, res_zero, rtol=1e-06, atol=1e-07)

def test_qsc_r1_3op_1t_exact_complex_reference_s1_7():
    """correlation_3op_1t must match explicit three-operator formula."""
    d = 2
    H = qt.Qobj(np.array([[0.35, 0.1 + 0.2j], [0.1 - 0.2j, -0.25]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=71, d=d)
    a_op = _complex_op(seed=73, d=d)
    b_op = _complex_op(seed=79, d=d)
    c_op = _complex_op(seed=83, d=d)
    taulist = np.linspace(0.0, 0.9, 5)
    res = correlation_3op_1t(H, rho0, taulist, [], a_op, b_op, c_op, solver='me')
    ref = np.zeros(len(taulist), dtype=complex)
    for i, tau in enumerate(taulist):
        U = (-1j * H * tau).expm()
        rho_mod = c_op * rho0 * a_op
        rho_t = U * rho_mod * U.dag()
        ref[i] = (b_op * rho_t).tr()
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_3op_2t_exact_complex_reference_s1_8():
    """correlation_3op_2t must match explicit two-time three-operator formula."""
    d = 2
    H = qt.Qobj(np.array([[0.25, 0.05 + 0.15j], [0.05 - 0.15j, -0.35]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=89, d=d)
    a_op = _complex_op(seed=97, d=d)
    b_op = _complex_op(seed=101, d=d)
    c_op = _complex_op(seed=103, d=d)
    tlist = np.array([0.0, 0.4])
    taulist = np.array([0.0, 0.3, 0.6])
    res = correlation_3op_2t(H, rho0, tlist, taulist, [], a_op, b_op, c_op, solver='me')
    ref = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, t in enumerate(tlist):
        U_t = (-1j * H * t).expm()
        rho_t = U_t * rho0 * U_t.dag()
        for j, tau in enumerate(taulist):
            U_tau = (-1j * H * tau).expm()
            rho_mod = c_op * rho_t * a_op
            rho_ev = U_tau * rho_mod * U_tau.dag()
            ref[i, j] = (b_op * rho_ev).tr()
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_3op_ket_state0_projected_s1_9():
    """correlation_3op with ket state0 must project to density matrix."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.1j], [-0.1j, -0.3]]), dims=[[d], [d]])
    psi = _complex_ket(seed=107, d=d)
    rho = psi.proj()
    a_op = _complex_op(seed=109, d=d)
    b_op = _complex_op(seed=113, d=d)
    c_op = _complex_op(seed=127, d=d)
    tlist = [0.0]
    taulist = np.array([0.0, 0.5])
    solver = corr._make_solver(H, [], None, None, 'me')
    res_ket = correlation_3op(solver, psi, tlist, taulist, a_op, b_op, c_op)
    res_rho = correlation_3op(solver, rho, tlist, taulist, a_op, b_op, c_op)
    np.testing.assert_allclose(res_ket, res_rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_3op_none_and_one_operators_identity_s1_10():
    """A/B/C in [None, 1] must be replaced by identity."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=131, d=d)
    b_op = _complex_op(seed=137, d=d)
    tlist = [0.0]
    taulist = np.array([0.0, 0.4])
    solver = corr._make_solver(H, [], None, None, 'me')
    res_none = correlation_3op(solver, rho0, tlist, taulist, None, b_op, None)
    res_one = correlation_3op(solver, rho0, tlist, taulist, 1, b_op, 1)
    np.testing.assert_allclose(res_none, res_one, rtol=1e-06, atol=1e-07)
    ref = np.zeros(len(taulist), dtype=complex)
    for i, tau in enumerate(taulist):
        U = (-1j * H * tau).expm()
        rho_t = U * rho0 * U.dag()
        ref[i] = (b_op * rho_t).tr()
    np.testing.assert_allclose(res_none[0], ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_3op_invalid_solver_type_raises_s1_11():
    """correlation_3op must raise TypeError for unsupported solver objects."""
    d = 2
    rho0 = _complex_rho(seed=139, d=d)
    with pytest.raises(TypeError):
        correlation_3op(object(), rho0, [0], [0], None, None, None)

def test_qsc_r1_3op_heomsolver_raises_typeerror_s1_12():
    """correlation_3op must raise TypeError for HEOMSolver."""
    d = 2
    rho0 = _complex_rho(seed=151, d=d)

    class FakeHEOM(corr.HEOMSolver):

        def __init__(self):
            pass
    with pytest.raises(TypeError):
        correlation_3op(FakeHEOM(), rho0, [0], [0], None, None, None)

def test_qsc_r1_make_solver_me_and_es_s1_13():
    """_make_solver must return MESolver for 'me' and 'es'."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    s_me = corr._make_solver(H, [], None, None, 'me')
    s_es = corr._make_solver(H, [], None, None, 'es')
    assert isinstance(s_me, corr.MESolver)
    assert isinstance(s_es, corr.MESolver)
    assert s_es.options['method'] == 'diag'

def test_qsc_r1_make_solver_mc_raises_s1_14():
    """_make_solver must raise ValueError for 'mc'."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    with pytest.raises(ValueError, match='MC solver'):
        corr._make_solver(H, [], None, None, 'mc')

def test_qsc_r1_coherence_g1_steady_state_default_s1_15():
    """coherence_function_g1 with state0=None uses steadystate."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    c_ops = [np.sqrt(0.3) * qt.sigmam()]
    a_op = qt.sigmam()
    taulist = np.linspace(0.0, 0.6, 4)
    g1_none, G1_none = coherence_function_g1(H, None, taulist, c_ops, a_op, solver='me')
    rho_ss = qt.steadystate(H, c_ops)
    g1_ss, G1_ss = coherence_function_g1(H, rho_ss, taulist, c_ops, a_op, solver='me')
    np.testing.assert_allclose(G1_none, G1_ss, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(g1_none, g1_ss, rtol=1e-05, atol=1e-06)

def test_qsc_r1_coherence_g2_steady_state_default_s1_16():
    """coherence_function_g2 with state0=None uses steadystate."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    c_ops = [np.sqrt(0.3) * qt.sigmam()]
    a_op = qt.sigmam()
    taulist = np.linspace(0.0, 0.6, 4)
    g2_none, G2_none = coherence_function_g2(H, None, taulist, c_ops, a_op, solver='me')
    rho_ss = qt.steadystate(H, c_ops)
    g2_ss, G2_ss = coherence_function_g2(H, rho_ss, taulist, c_ops, a_op, solver='me')
    np.testing.assert_allclose(G2_none, G2_ss, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(g2_none, g2_ss, rtol=1e-05, atol=1e-06)

def test_qsc_r1_corr_3op_1row_direct_s1_17():
    """_corr_3op_1row must compute one row of the correlation matrix."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=167, d=d)
    b_op = _complex_op(seed=173, d=d)
    taulist = np.array([0.0, 0.3, 0.6])
    n_tau = len(taulist)
    solver = corr._make_solver(H, [], None, None, 'me')
    solver.options['normalize_output'] = False
    solver.options['progress_bar'] = False
    task_data = (rho0, taulist, n_tau)
    row = corr._corr_3op_1row(task_data, solver, b_op, n_tau)
    ref = np.zeros(n_tau, dtype=complex)
    for i, tau in enumerate(taulist):
        U = (-1j * H * tau).expm()
        rho_t = U * rho0 * U.dag()
        ref[i] = (b_op * rho_t).tr()
    np.testing.assert_allclose(row, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_corr_3op_1row_zero_n_compute_s1_18():
    """_corr_3op_1row with n_compute=0 returns all zeros."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=179, d=d)
    b_op = _complex_op(seed=181, d=d)
    taulist = np.array([0.0, 0.3, 0.6])
    n_tau = len(taulist)
    solver = corr._make_solver(H, [], None, None, 'me')
    solver.options['normalize_output'] = False
    solver.options['progress_bar'] = False
    task_data = (rho0, taulist, 0)
    row = corr._corr_3op_1row(task_data, solver, b_op, n_tau)
    np.testing.assert_allclose(row, np.zeros(n_tau, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r1_complex_phase_nonzero_imaginary_s1_19():
    """Correlation with complex-phase operators must produce nonzero imaginary parts."""
    d = 2
    H = qt.Qobj(np.array([[0.5, 0.0], [0.0, -0.5]]), dims=[[d], [d]])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho0 = qt.Qobj(np.outer(psi, psi.conj()), dims=[[d], [d]])
    a_op = qt.Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex), dims=[[d], [d]])
    b_op = qt.Qobj(np.array([[0.0, 0.0], [np.exp(1j * np.pi / 4), 0.0]], dtype=complex), dims=[[d], [d]])
    taulist = np.array([0.0, 0.5, 1.0])
    res = correlation_2op_1t(H, rho0, taulist, [], a_op, b_op, solver='me')
    expected_0 = np.exp(1j * np.pi / 4) * 0.36
    np.testing.assert_allclose(res[0], expected_0, rtol=1e-05, atol=1e-06)
    assert abs(np.imag(res[0])) > 0.001

def test_qsc_r1_2op_1t_unitary_covariance_s1_20():
    """Correlation is covariant under simultaneous unitary transformation."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.1j], [-0.1j, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=191, d=d)
    a_op = _complex_op(seed=193, d=d)
    b_op = _complex_op(seed=197, d=d)
    taulist = np.array([0.0, 0.4, 0.8])
    V = _complex_unitary(seed=199, d=d)
    H_v = V * H * V.dag()
    rho_v = V * rho0 * V.dag()
    a_v = V * a_op * V.dag()
    b_v = V * b_op * V.dag()
    res = correlation_2op_1t(H, rho0, taulist, [], a_op, b_op, solver='me')
    res_v = correlation_2op_1t(H_v, rho_v, taulist, [], a_v, b_v, solver='me')
    np.testing.assert_allclose(res, res_v, rtol=1e-05, atol=1e-06)

def test_qsc_r1_me_vs_es_solver_equivalence_s1_21():
    """solver='me' and solver='es' must agree on the same complex input."""
    d = 2
    H = qt.Qobj(np.array([[0.4, 0.1 + 0.05j], [0.1 - 0.05j, -0.4]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=229, d=d)
    a_op = _complex_op(seed=233, d=d)
    b_op = _complex_op(seed=239, d=d)
    taulist = np.array([0.0, 0.3, 0.6])
    res_me = correlation_2op_1t(H, rho0, taulist, [], a_op, b_op, solver='me')
    res_es = correlation_2op_1t(H, rho0, taulist, [], a_op, b_op, solver='es')
    np.testing.assert_allclose(res_me, res_es, rtol=1e-05, atol=1e-06)

def test_qsc_r1_3op_1t_d3_complex_s1_22():
    """correlation_3op_1t must work for d=3 complex operators."""
    d = 3
    rng = np.random.default_rng(241)
    H_mat = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_mat = 0.5 * (H_mat + H_mat.conj().T)
    H = qt.Qobj(H_mat, dims=[[d], [d]])
    rho0 = _complex_rho(seed=251, d=d)
    a_op = _complex_op(seed=257, d=d)
    b_op = _complex_op(seed=263, d=d)
    c_op = _complex_op(seed=269, d=d)
    taulist = np.array([0.0, 0.2, 0.4])
    res = correlation_3op_1t(H, rho0, taulist, [], a_op, b_op, c_op, solver='me')
    ref = np.zeros(len(taulist), dtype=complex)
    for i, tau in enumerate(taulist):
        U = (-1j * H * tau).expm()
        rho_mod = c_op * rho0 * a_op
        rho_t = U * rho_mod * U.dag()
        ref[i] = (b_op * rho_t).tr()
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_noncommuting_operators_s1_23():
    """Non-commuting a_op, b_op must produce distinct forward/reverse results."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=271, d=d)
    a_op = qt.sigmax()
    b_op = qt.sigmay() + 0.5 * qt.sigmaz()
    taulist = np.array([0.0, 0.5])
    res_fwd = correlation_2op_1t(H, rho0, taulist, [], a_op, b_op, solver='me', reverse=False)
    res_rev = correlation_2op_1t(H, rho0, taulist, [], a_op, b_op, solver='me', reverse=True)
    np.testing.assert_allclose(res_fwd[0], res_rev[0], rtol=1e-05, atol=1e-06)
    assert abs(res_fwd[1] - res_rev[1]) > 1e-06

def test_qsc_r1_map_serial_vs_parallel_s1_24():
    """map='serial' and map='parallel' must produce identical results."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=277, d=d)
    a_op = _complex_op(seed=281, d=d)
    b_op = _complex_op(seed=283, d=d)
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.4])
    res_serial = correlation_2op_2t(H, rho0, tlist, taulist, [], a_op, b_op, solver='me', map='serial')
    res_parallel = correlation_2op_2t(H, rho0, tlist, taulist, [], a_op, b_op, solver='me', map='parallel')
    np.testing.assert_allclose(res_serial, res_parallel, rtol=1e-05, atol=1e-06)

def test_qsc_r1_options_restored_after_correlation_s1_25():
    """_correlation_3op_dm must restore solver.options after execution."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=313, d=d)
    a_op = _complex_op(seed=317, d=d)
    b_op = _complex_op(seed=331, d=d)
    taulist = np.array([0.0, 0.3])
    solver = corr._make_solver(H, [], None, None, 'me')
    old_opts = solver.options.copy()
    correlation_3op(solver, rho0, [0], taulist, 1, a_op, b_op)
    assert solver.options['normalize_output'] == old_opts['normalize_output']
    assert solver.options['progress_bar'] == old_opts['progress_bar']

def test_qsc_r1_2op_2t_reverse_s1_26():
    """correlation_2op_2t with reverse=True swaps operator roles."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=337, d=d)
    a_op = _complex_op(seed=347, d=d)
    b_op = _complex_op(seed=349, d=d)
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.4])
    res = correlation_2op_2t(H, rho0, tlist, taulist, [], a_op, b_op, solver='me', reverse=True)
    ref = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, t in enumerate(tlist):
        U_t = (-1j * H * t).expm()
        rho_t = U_t * rho0 * U_t.dag()
        for j, tau in enumerate(taulist):
            U_tau = (-1j * H * tau).expm()
            rho_mod = rho_t * a_op
            rho_ev = U_tau * rho_mod * U_tau.dag()
            ref[i, j] = (b_op * rho_ev).tr()
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_3op_2t_max_t_plus_tau_s1_27():
    """correlation_3op_2t with max_t_plus_tau truncates correctly."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=353, d=d)
    a_op = _complex_op(seed=359, d=d)
    b_op = _complex_op(seed=367, d=d)
    c_op = _complex_op(seed=373, d=d)
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.3, 0.6])
    res = correlation_3op_2t(H, rho0, tlist, taulist, [], a_op, b_op, c_op, solver='me', max_t_plus_tau=0.7)
    assert res[1, 1] == 0.0
    assert res[1, 2] == 0.0
    assert abs(res[0, 2]) > 1e-08

def test_qsc_r1_3op_2t_tlist_none_s1_28():
    """correlation_3op_2t with tlist=None defaults to [0]."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=379, d=d)
    a_op = _complex_op(seed=383, d=d)
    b_op = _complex_op(seed=389, d=d)
    c_op = _complex_op(seed=397, d=d)
    taulist = np.array([0.0, 0.4])
    res_none = correlation_3op_2t(H, rho0, None, taulist, [], a_op, b_op, c_op, solver='me')
    res_zero = correlation_3op_2t(H, rho0, [0], taulist, [], a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res_none, res_zero, rtol=1e-06, atol=1e-07)

def test_qsc_r1_3op_2t_steady_state_default_s1_29():
    """correlation_3op_2t with state0=None uses steadystate."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    c_ops = [np.sqrt(0.3) * qt.sigmam()]
    a_op = qt.sigmam()
    b_op = qt.sigmap()
    c_op = qt.qeye(d)
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.4])
    res_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = qt.steadystate(H, c_ops)
    res_ss = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res_none, res_ss, rtol=1e-05, atol=1e-06)

def test_qsc_r1_3op_1t_steady_state_default_s1_30():
    """correlation_3op_1t with state0=None uses steadystate."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    c_ops = [np.sqrt(0.3) * qt.sigmam()]
    a_op = qt.sigmam()
    b_op = qt.sigmap()
    c_op = qt.qeye(d)
    taulist = np.array([0.0, 0.4])
    res_none = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = qt.steadystate(H, c_ops)
    res_ss = correlation_3op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res_none, res_ss, rtol=1e-05, atol=1e-06)

def test_qsc_r1_2op_2t_steady_state_default_s1_31():
    """correlation_2op_2t with state0=None uses steadystate."""
    d = 2
    H = qt.Qobj(np.array([[0.2, 0.0], [0.0, -0.2]]), dims=[[d], [d]])
    c_ops = [np.sqrt(0.3) * qt.sigmam()]
    a_op = qt.sigmam()
    b_op = qt.sigmap()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.4])
    res_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    rho_ss = qt.steadystate(H, c_ops)
    res_ss = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res_none, res_ss, rtol=1e-05, atol=1e-06)

def test_qsc_r1_3op_brsolver_s1_32():
    """correlation_3op must accept BRSolver and produce correct results."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=401, d=d)
    a_op = _complex_op(seed=409, d=d)
    b_op = _complex_op(seed=419, d=d)
    taulist = np.array([0.0, 0.3])
    br_solver = corr.BRSolver(H, [], [])
    res = correlation_3op(br_solver, rho0, [0], taulist, 1, a_op, b_op)
    me_solver = corr._make_solver(H, [], None, None, 'me')
    ref = correlation_3op(me_solver, rho0, [0], taulist, 1, a_op, b_op)
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_3op_map_kw_s1_33():
    """correlation_3op must accept map_kw parameter."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=421, d=d)
    a_op = _complex_op(seed=431, d=d)
    b_op = _complex_op(seed=433, d=d)
    taulist = np.array([0.0, 0.3])
    solver = corr._make_solver(H, [], None, None, 'me')
    res = correlation_3op(solver, rho0, [0], taulist, 1, a_op, b_op, map='serial', map_kw={})
    ref = correlation_3op(solver, rho0, [0], taulist, 1, a_op, b_op)
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_3op_max_t_plus_tau_partial_rows_s1_34():
    """max_t_plus_tau must zero out entries beyond cutoff for each t."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=443, d=d)
    a_op = _complex_op(seed=449, d=d)
    b_op = _complex_op(seed=457, d=d)
    c_op = _complex_op(seed=461, d=d)
    tlist = np.array([0.0, 0.2, 0.4])
    taulist = np.array([0.0, 0.2, 0.4, 0.6])
    res = correlation_3op_2t(H, rho0, tlist, taulist, [], a_op, b_op, c_op, solver='me', max_t_plus_tau=0.5)
    assert abs(res[0, 0]) > 1e-08
    assert abs(res[0, 1]) > 1e-08
    assert abs(res[0, 2]) > 1e-08
    assert res[0, 3] == 0.0
    assert abs(res[1, 0]) > 1e-08
    assert abs(res[1, 1]) > 1e-08
    assert res[1, 2] == 0.0
    assert res[1, 3] == 0.0
    assert abs(res[2, 0]) > 1e-08
    assert res[2, 1] == 0.0
    assert res[2, 2] == 0.0
    assert res[2, 3] == 0.0

def test_qsc_r1_3op_taulist_list_input_s1_35():
    """correlation_3op must accept taulist as a Python list."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=463, d=d)
    a_op = _complex_op(seed=467, d=d)
    b_op = _complex_op(seed=479, d=d)
    taulist_list = [0.0, 0.3, 0.6]
    taulist_arr = np.array(taulist_list)
    solver = corr._make_solver(H, [], None, None, 'me')
    res_list = correlation_3op(solver, rho0, [0], taulist_list, 1, a_op, b_op)
    res_arr = correlation_3op(solver, rho0, [0], taulist_arr, 1, a_op, b_op)
    np.testing.assert_allclose(res_list, res_arr, rtol=1e-06, atol=1e-07)

def test_qsc_r1_3op_empty_taulist_s1_36():
    """correlation_3op with empty taulist returns empty array."""
    d = 2
    H = qt.Qobj(np.array([[0.3, 0.0], [0.0, -0.3]]), dims=[[d], [d]])
    rho0 = _complex_rho(seed=541, d=d)
    a_op = _complex_op(seed=547, d=d)
    b_op = _complex_op(seed=557, d=d)
    solver = corr._make_solver(H, [], None, None, 'me')
    res = correlation_3op(solver, rho0, [0], [], 1, a_op, b_op)
    assert res.shape == (1, 0)

def test_qsc_r1_2op_1t_entangled_2qubit_s1_37():
    """correlation_2op_1t with entangled 2-qubit complex-phase state."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho0 = qt.Qobj(np.outer(psi, psi.conj()), dims=[[2, 2], [2, 2]])
    H = qt.tensor(qt.sigmaz(), qt.qeye(2)) + 0.5 * qt.tensor(qt.qeye(2), qt.sigmaz())
    a_op = qt.tensor(qt.sigmam(), qt.qeye(2))
    b_op = qt.tensor(qt.sigmap(), qt.qeye(2))
    taulist = np.array([0.0, 0.5])
    res = correlation_2op_1t(H, rho0, taulist, [], a_op, b_op, solver='me')
    ref = np.zeros(len(taulist), dtype=complex)
    for i, tau in enumerate(taulist):
        U = (-1j * H * tau).expm()
        rho_mod = b_op * rho0
        rho_t = U * rho_mod * U.dag()
        ref[i] = (a_op * rho_t).tr()
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_3op_2qubit_xyx_observable_s1_38():
    """correlation_3op with 2-qubit XYX Pauli string (odd Y)."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rho0 = qt.Qobj(np.outer(psi, psi.conj()), dims=[[2, 2], [2, 2]])
    H = qt.tensor(qt.sigmaz(), qt.qeye(2)) + 0.5 * qt.tensor(qt.qeye(2), qt.sigmaz())
    a_op = qt.tensor(qt.sigmam(), qt.qeye(2))
    b_op = qt.tensor(qt.sigmax(), qt.sigmay())
    c_op = qt.tensor(qt.sigmap(), qt.qeye(2))
    taulist = np.array([0.0, 0.4])
    res = correlation_3op_1t(H, rho0, taulist, [], a_op, b_op, c_op, solver='me')
    ref = np.zeros(len(taulist), dtype=complex)
    for i, tau in enumerate(taulist):
        U = (-1j * H * tau).expm()
        rho_mod = c_op * rho0 * a_op
        rho_t = U * rho_mod * U.dag()
        ref[i] = (b_op * rho_t).tr()
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

# === Segment 2 ===
import numpy as np
import pytest
import qutip as qt
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
import qutip.solver.correlation as corr
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver

def _complex_rho_s2(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return qt.Qobj(rho, dims=[[d], [d]])

def _complex_ket_s2(d=2, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return qt.Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_op_s2(d=2, seed=11):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return qt.Qobj(M, dims=[[d], [d]])

def _herm_op(d=2, seed=13):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    M = M + M.conj().T
    return qt.Qobj(M, dims=[[d], [d]])

def _simple_hamiltonian(d=2, seed=3):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    M = M + M.conj().T
    return qt.Qobj(M, dims=[[d], [d]])

def test_qsc_r2_2op_1t_matches_explicit_evolution_s2_1():
    """correlation_2op_1t must equal <A(tau) B(0)> computed by explicit
    density-matrix evolution of B rho0."""
    H = _simple_hamiltonian(2, seed=101)
    rho0 = _complex_rho_s2(2, seed=102)
    a_op = _complex_op_s2(2, seed=103)
    b_op = _complex_op_s2(2, seed=104)
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 1.0, 6)
    res = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    rho_mod = b_op * rho0
    ref = qt.mesolve(H, rho_mod, taulist, c_ops=c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_1t_identity_operators_s2_2():
    """With a_op = b_op = identity, correlation must equal 1 at all tau."""
    H = _simple_hamiltonian(2, seed=121)
    rho0 = _complex_rho_s2(2, seed=122)
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 1.0, 5)
    eye = qt.qeye(2)
    res = correlation_2op_1t(H, rho0, taulist, c_ops, eye, eye)
    np.testing.assert_allclose(res, np.ones_like(taulist), rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_matches_explicit_evolution_s2_3():
    """correlation_2op_2t must equal <A(t+tau) B(t)> for each (t, tau)."""
    H = _simple_hamiltonian(2, seed=201)
    rho0 = _complex_rho_s2(2, seed=202)
    a_op = _complex_op_s2(2, seed=203)
    b_op = _complex_op_s2(2, seed=204)
    c_ops = [0.1 * qt.sigmam()]
    tlist = np.array([0.0, 0.3, 0.6])
    taulist = np.array([0.0, 0.2, 0.4])
    res = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op)
    assert res.shape == (len(tlist), len(taulist))
    rho_t = qt.mesolve(H, rho0, tlist, c_ops=c_ops).states
    for i, t in enumerate(tlist):
        rho_mod = b_op * rho_t[i]
        ref_row = qt.mesolve(H, rho_mod, taulist + t, c_ops=c_ops, e_ops=[a_op]).expect[0]
        np.testing.assert_allclose(res[i], ref_row, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_t0_slice_equals_1t_s2_4():
    """The t=0 row of correlation_2op_2t must equal correlation_2op_1t."""
    H = _simple_hamiltonian(2, seed=211)
    rho0 = _complex_rho_s2(2, seed=212)
    a_op = _complex_op_s2(2, seed=213)
    b_op = _complex_op_s2(2, seed=214)
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 0.6, 4)
    res_2t = correlation_2op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op)
    res_1t = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(res_2t[0], res_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_max_t_plus_tau_truncation_s2_5():
    """max_t_plus_tau must zero out entries where t + tau exceeds the bound."""
    H = _simple_hamiltonian(2, seed=221)
    rho0 = _complex_rho_s2(2, seed=222)
    a_op = _complex_op_s2(2, seed=223)
    b_op = _complex_op_s2(2, seed=224)
    c_ops = [0.1 * qt.sigmam()]
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.3, 0.6])
    max_t = 0.7
    res = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, max_t_plus_tau=max_t)
    np.testing.assert_allclose(res[1, 1:], 0.0, atol=1e-12)
    assert np.any(np.abs(res[0, 2]) > 1e-08)

def test_qsc_r2_3op_1t_matches_explicit_evolution_s2_6():
    """correlation_3op_1t must equal <A B(tau) C> with explicit evolution."""
    H = _simple_hamiltonian(2, seed=301)
    rho0 = _complex_rho_s2(2, seed=302)
    a_op = _complex_op_s2(2, seed=303)
    b_op = _complex_op_s2(2, seed=304)
    c_op = _complex_op_s2(2, seed=305)
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 0.8, 5)
    res = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op)
    rho_mod = c_op * rho0 * a_op
    ref = qt.mesolve(H, rho_mod, taulist, c_ops=c_ops, e_ops=[b_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_matches_explicit_evolution_s2_7():
    """correlation_3op_2t must equal <A B(t+tau) C> for each (t, tau)."""
    H = _simple_hamiltonian(2, seed=311)
    rho0 = _complex_rho_s2(2, seed=312)
    a_op = _complex_op_s2(2, seed=313)
    b_op = _complex_op_s2(2, seed=314)
    c_op = _complex_op_s2(2, seed=315)
    c_ops = [0.1 * qt.sigmam()]
    tlist = np.array([0.0, 0.4])
    taulist = np.array([0.0, 0.25, 0.5])
    res = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert res.shape == (len(tlist), len(taulist))
    rho_t = qt.mesolve(H, rho0, tlist, c_ops=c_ops).states
    for i, t in enumerate(tlist):
        rho_mod = c_op * rho_t[i] * a_op
        ref_row = qt.mesolve(H, rho_mod, taulist + t, c_ops=c_ops, e_ops=[b_op]).expect[0]
        np.testing.assert_allclose(res[i], ref_row, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_1t_identity_operators_s2_8():
    """With all three operators identity, correlation must be 1."""
    H = _simple_hamiltonian(2, seed=321)
    rho0 = _complex_rho_s2(2, seed=322)
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 0.5, 4)
    eye = qt.qeye(2)
    res = correlation_3op_1t(H, rho0, taulist, c_ops, eye, eye, eye)
    np.testing.assert_allclose(res, np.ones_like(taulist), rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_solver_ket_and_dm_agree_s2_9():
    """correlation_3op with a ket state0 must match the density-matrix form."""
    H = _simple_hamiltonian(2, seed=401)
    ket0 = _complex_ket_s2(2, seed=402)
    dm0 = ket0.proj()
    a_op = _complex_op_s2(2, seed=403)
    b_op = _complex_op_s2(2, seed=404)
    c_op = _complex_op_s2(2, seed=405)
    c_ops = [0.1 * qt.sigmam()]
    solver = corr._make_solver(H, c_ops, None, None, 'me')
    tlist = [0.0]
    taulist = np.linspace(0, 0.6, 4)
    res_ket = correlation_3op(solver, ket0, tlist, taulist, a_op, b_op, c_op)
    res_dm = correlation_3op(solver, dm0, tlist, taulist, a_op, b_op, c_op)
    np.testing.assert_allclose(res_ket, res_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_none_operators_are_identity_s2_10():
    """None operators in correlation_3op must behave as identity."""
    H = _simple_hamiltonian(2, seed=411)
    rho0 = _complex_rho_s2(2, seed=412)
    b_op = _complex_op_s2(2, seed=413)
    c_ops = [0.1 * qt.sigmam()]
    solver = corr._make_solver(H, c_ops, None, None, 'me')
    taulist = np.linspace(0, 0.5, 4)
    res_none = correlation_3op(solver, rho0, [0.0], taulist, None, b_op, None)
    eye = qt.qeye(2)
    res_eye = correlation_3op(solver, rho0, [0.0], taulist, eye, b_op, eye)
    np.testing.assert_allclose(res_none, res_eye, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_restores_solver_options_s2_11():
    """correlation_3op must restore solver.options after execution."""
    H = _simple_hamiltonian(2, seed=421)
    rho0 = _complex_rho_s2(2, seed=422)
    a_op = _complex_op_s2(2, seed=423)
    c_ops = [0.1 * qt.sigmam()]
    solver = corr._make_solver(H, c_ops, None, None, 'me')
    before = solver.options.copy()
    correlation_3op(solver, rho0, [0.0], np.linspace(0, 0.3, 3), a_op, a_op, a_op)
    after = solver.options
    assert after['normalize_output'] == before['normalize_output']
    assert after['progress_bar'] == before['progress_bar']

def test_qsc_r2_make_solver_mc_raises_s2_12():
    """_make_solver with solver='mc' must raise ValueError."""
    H = _simple_hamiltonian(2, seed=441)
    c_ops = [0.1 * qt.sigmam()]
    with pytest.raises(ValueError, match='MC solver'):
        corr._make_solver(H, c_ops, None, None, 'mc')

def test_qsc_r2_make_solver_es_uses_diag_s2_13():
    """_make_solver with solver='es' must return a MESolver with diag method."""
    H = _simple_hamiltonian(2, seed=451)
    c_ops = [0.1 * qt.sigmam()]
    solver = corr._make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_qsc_r2_g1_g2_steady_state_default_s2_14():
    """When state0 is None, g1/g2 must use the steady state."""
    H = _simple_hamiltonian(2, seed=521)
    a_op = _complex_op_s2(2, seed=522)
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 0.4, 3)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op)
    ss = qt.steadystate(H, c_ops)
    n0 = qt.expect(a_op.dag() * a_op, ss)
    G1_ref = qt.mesolve(H, a_op * ss, taulist, c_ops=c_ops, e_ops=[a_op.dag()]).expect[0]
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g1[0], 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_corr_3op_1row_direct_s2_15():
    """_corr_3op_1row must compute the expected row of the correlation matrix."""
    H = _simple_hamiltonian(2, seed=601)
    rho0 = _complex_rho_s2(2, seed=602)
    b_op = _complex_op_s2(2, seed=603)
    c_ops = [0.1 * qt.sigmam()]
    solver = corr._make_solver(H, c_ops, None, None, 'me')
    taulist = np.linspace(0, 0.5, 4)
    n_tau = len(taulist)
    task_data = (rho0, taulist, n_tau)
    row = corr._corr_3op_1row(task_data, solver, b_op, n_tau)
    ref = qt.mesolve(H, rho0, taulist, c_ops=c_ops, e_ops=[b_op]).expect[0]
    np.testing.assert_allclose(row, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_corr_3op_1row_zero_compute_s2_16():
    """_corr_3op_1row with n_compute=0 must return all zeros."""
    H = _simple_hamiltonian(2, seed=611)
    rho0 = _complex_rho_s2(2, seed=612)
    b_op = _complex_op_s2(2, seed=613)
    c_ops = [0.1 * qt.sigmam()]
    solver = corr._make_solver(H, c_ops, None, None, 'me')
    n_tau = 4
    task_data = (rho0, np.array([]), 0)
    row = corr._corr_3op_1row(task_data, solver, b_op, n_tau)
    np.testing.assert_allclose(row, np.zeros(n_tau), atol=1e-12)

def test_qsc_r2_2op_1t_equals_3op_1t_with_identity_s2_17():
    """correlation_2op_1t(a, b) must equal correlation_3op_1t(I, a, b)."""
    H = _simple_hamiltonian(2, seed=701)
    rho0 = _complex_rho_s2(2, seed=702)
    a_op = _complex_op_s2(2, seed=703)
    b_op = _complex_op_s2(2, seed=704)
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 0.6, 4)
    eye = qt.qeye(2)
    res_2op = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    res_3op = correlation_3op_1t(H, rho0, taulist, c_ops, eye, a_op, b_op)
    np.testing.assert_allclose(res_2op, res_3op, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_equals_3op_2t_with_identity_s2_18():
    """correlation_2op_2t(a, b) must equal correlation_3op_2t(I, a, b)."""
    H = _simple_hamiltonian(2, seed=711)
    rho0 = _complex_rho_s2(2, seed=712)
    a_op = _complex_op_s2(2, seed=713)
    b_op = _complex_op_s2(2, seed=714)
    c_ops = [0.1 * qt.sigmam()]
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2])
    eye = qt.qeye(2)
    res_2op = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op)
    res_3op = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, eye, a_op, b_op)
    np.testing.assert_allclose(res_2op, res_3op, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_1t_unitary_covariance_s2_19():
    """Under a global unitary V, correlation transforms covariantly:
    <A(tau) B> with H' = V H V†, rho' = V rho V†, A' = V A V†, B' = V B V†
    must equal the original correlation."""
    H = _simple_hamiltonian(2, seed=801)
    rho0 = _complex_rho_s2(2, seed=802)
    a_op = _complex_op_s2(2, seed=803)
    b_op = _complex_op_s2(2, seed=804)
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 0.5, 4)
    rng = np.random.default_rng(805)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = qt.Qobj(Q * ph, dims=[[2], [2]])
    res_orig = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    H2 = V * H * V.dag()
    rho2 = V * rho0 * V.dag()
    a2 = V * a_op * V.dag()
    b2 = V * b_op * V.dag()
    c_ops2 = [V * c * V.dag() for c in c_ops]
    res_trans = correlation_2op_1t(H2, rho2, taulist, c_ops2, a2, b2)
    np.testing.assert_allclose(res_orig, res_trans, rtol=1e-06, atol=1e-07)

def test_qsc_r2_noncommuting_2op_1t_asymmetry_s2_20():
    """For non-commuting A, B, <A(tau) B> != <B(tau) A> in general."""
    H = _simple_hamiltonian(2, seed=901)
    rho0 = _complex_rho_s2(2, seed=902)
    a_op = qt.sigmax()
    b_op = qt.sigmay() + 0.5 * qt.sigmaz()
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 0.5, 4)
    res_ab = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    res_ba = correlation_2op_1t(H, rho0, taulist, c_ops, b_op, a_op)
    assert not np.allclose(res_ab, res_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qutrit_2op_1t_s2_21():
    """correlation_2op_1t must work for d=3 complex inputs."""
    H = _simple_hamiltonian(3, seed=1101)
    rho0 = _complex_rho_s2(3, seed=1102)
    a_op = _complex_op_s2(3, seed=1103)
    b_op = _complex_op_s2(3, seed=1104)
    c_ops = [0.1 * qt.Qobj(np.diag([0, 1, 2]).astype(complex), dims=[[3], [3]])]
    taulist = np.linspace(0, 0.5, 4)
    res = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    rho_mod = b_op * rho0
    ref = qt.mesolve(H, rho_mod, taulist, c_ops=c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_1t_time_dependent_args_s2_22():
    """correlation_2op_1t must support time-dependent H with args."""
    H0 = _simple_hamiltonian(2, seed=1201)
    H1 = _herm_op(2, seed=1202)
    H = [H0, [H1, 'cos(w*t)']]
    args = {'w': 1.5}
    rho0 = _complex_rho_s2(2, seed=1203)
    a_op = _complex_op_s2(2, seed=1204)
    b_op = _complex_op_s2(2, seed=1205)
    c_ops = [0.1 * qt.sigmam()]
    taulist = np.linspace(0, 0.5, 4)
    res = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, args=args)
    rho_mod = b_op * rho0
    ref = qt.mesolve(H, rho_mod, taulist, c_ops=c_ops, e_ops=[a_op], args=args).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2qubit_entangled_2op_1t_s2_23():
    """correlation_2op_1t must work on a 2-qubit entangled complex state."""
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    ket0 = qt.Qobj(psi.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    rho0 = ket0.proj()
    H = qt.tensor(qt.sigmaz(), qt.sigmaz()) + 0.3 * qt.tensor(qt.sigmax(), qt.sigmay())
    a_op = qt.tensor(qt.sigmax(), qt.qeye(2))
    b_op = qt.tensor(qt.qeye(2), qt.sigmay())
    c_ops = [0.05 * qt.tensor(qt.sigmam(), qt.qeye(2))]
    taulist = np.linspace(0, 0.4, 3)
    res = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    rho_mod = b_op * rho0
    ref = qt.mesolve(H, rho_mod, taulist, c_ops=c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_map_serial_consistency_s2_24():
    """correlation_3op with map='serial' must be deterministic and consistent."""
    H = _simple_hamiltonian(2, seed=1301)
    rho0 = _complex_rho_s2(2, seed=1302)
    a_op = _complex_op_s2(2, seed=1303)
    b_op = _complex_op_s2(2, seed=1304)
    c_op = _complex_op_s2(2, seed=1305)
    c_ops = [0.1 * qt.sigmam()]
    solver = corr._make_solver(H, c_ops, None, None, 'me')
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.15])
    res1 = correlation_3op(solver, rho0, tlist, taulist, a_op, b_op, c_op, map='serial')
    res2 = correlation_3op(solver, rho0, tlist, taulist, a_op, b_op, c_op, map='serial')
    np.testing.assert_allclose(res1, res2, rtol=1e-12, atol=1e-12)

def test_qsc_r2_2op_1t_empty_taulist_s2_25():
    """correlation_2op_1t with empty taulist must return empty array."""
    H = _simple_hamiltonian(2, seed=1401)
    rho0 = _complex_rho_s2(2, seed=1402)
    a_op = _complex_op_s2(2, seed=1403)
    b_op = _complex_op_s2(2, seed=1404)
    c_ops = [0.1 * qt.sigmam()]
    res = correlation_2op_1t(H, rho0, np.array([]), c_ops, a_op, b_op)
    assert res.shape == (0,)

def test_qsc_r2_3op_2t_max_t_plus_tau_s2_26():
    """correlation_3op_2t must zero entries beyond max_t_plus_tau."""
    H = _simple_hamiltonian(2, seed=1501)
    rho0 = _complex_rho_s2(2, seed=1502)
    a_op = _complex_op_s2(2, seed=1503)
    b_op = _complex_op_s2(2, seed=1504)
    c_op = _complex_op_s2(2, seed=1505)
    c_ops = [0.1 * qt.sigmam()]
    tlist = np.array([0.0, 0.4])
    taulist = np.array([0.0, 0.2, 0.5])
    max_t = 0.6
    res = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op, max_t_plus_tau=max_t)
    np.testing.assert_allclose(res[1, 2], 0.0, atol=1e-12)
    assert abs(res[0, 2]) > 1e-08
