"""Tests for qutip.solver.correlation."""

import numpy as np
import pytest
import qutip as qt

from qutip.solver.correlation import (
    correlation_3op,
    correlation_2op_1t,
    correlation_2op_2t,
    correlation_3op_1t,
    correlation_3op_2t,
    coherence_function_g1,
    coherence_function_g2,
)
import qutip.solver.correlation as corr


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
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
    return {
        "N": N, "a": a, "alpha": alpha, "coh": coh,
        "omega": omega, "H": H, "kappa": kappa, "c_ops": c_ops,
    }


@pytest.fixture(scope="module")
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
    return {
        "sx": sx, "sp": sp, "sm": sm,
        "H": H, "c_ops": c_ops, "rho_ss": rho_ss,
    }


# ---------------------------------------------------------------------------
# Module metadata
# ---------------------------------------------------------------------------

def test_all_exports():
    expected = {
        'correlation_3op',
        'correlation_2op_1t', 'correlation_2op_2t',
        'correlation_3op_1t', 'correlation_3op_2t',
        'coherence_function_g1', 'coherence_function_g2',
    }
    assert set(corr.__all__) == expected
    for name in expected:
        assert hasattr(corr, name)


# ---------------------------------------------------------------------------
# correlation_2op_1t
# ---------------------------------------------------------------------------

class TestCorrelation2op1t:
    def test_free_oscillator_analytic(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        omega, alpha = osc["omega"], osc["alpha"]
        taus = np.array([0.0, 0.3, 0.8, 1.5])
        corr_val = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        # In the undamped free oscillator, <a^dag(tau) a(0)> = |alpha|^2 e^{i omega tau}
        expected = abs(alpha) ** 2 * np.exp(1j * omega * taus)
        np.testing.assert_allclose(corr_val, expected, atol=1e-6)

    def test_reverse_returns_complex_conjugate_for_stationary(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        taus = np.linspace(0, 1.5, 6)
        fwd = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        rev = correlation_2op_1t(H, coh, taus, [], a.dag(), a, reverse=True)
        np.testing.assert_allclose(rev, np.conj(fwd), atol=1e-6)

    def test_damped_oscillator_analytic(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        c_ops, omega, kappa, alpha = (
            osc["c_ops"], osc["omega"], osc["kappa"], osc["alpha"]
        )
        taus = np.array([0.0, 0.5, 1.0, 2.0])
        corr_val = correlation_2op_1t(H, coh, taus, c_ops, a.dag(), a)
        expected = abs(alpha) ** 2 * np.exp(
            -(kappa / 2) * taus + 1j * omega * taus
        )
        np.testing.assert_allclose(corr_val, expected, atol=1e-5)

    def test_two_level_decay(self):
        # Two-level truncation of the oscillator: destroy(2) lowers |1> to |0>.
        a = qt.destroy(2)
        gamma = 0.7
        H = 0 * qt.sigmaz()
        c_ops = [np.sqrt(gamma) * a]
        excited = qt.basis(2, 1)
        taus = np.array([0.0, 0.5, 1.0, 2.0])
        corr_val = correlation_2op_1t(H, excited, taus, c_ops, a.dag(), a)
        # <a^dag(tau) a(0)> on |1><1| decays as exp(-gamma tau / 2)
        np.testing.assert_allclose(corr_val, np.exp(-gamma * taus / 2), atol=1e-6)

    def test_ket_and_density_matrix_consistent(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        taus = np.array([0.0, 0.4, 1.1])
        r_ket = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        r_dm = correlation_2op_1t(H, coh.proj(), taus, [], a.dag(), a)
        np.testing.assert_allclose(r_ket, r_dm, atol=1e-7)

    def test_state0_none_uses_steady_state(self, tls):
        H, c_ops, rho_ss = tls["H"], tls["c_ops"], tls["rho_ss"]
        sp, sm = tls["sp"], tls["sm"]
        taus = np.array([0.0, 0.3, 0.7, 1.5])
        r_none = correlation_2op_1t(H, None, taus, c_ops, sp, sm)
        r_rho = correlation_2op_1t(H, rho_ss, taus, c_ops, sp, sm)
        np.testing.assert_allclose(r_none, r_rho, atol=1e-6)

    def test_N_validates_tau_zero_invariant(self, osc):
        # correlation at tau=0 is <A(0) B(0)> = Tr(A B rho)
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        r = correlation_2op_1t(H, coh, [0.0], c_ops, a.dag(), a)
        assert np.isclose(r[0], qt.expect(a.dag() * a, coh.proj()), atol=1e-6)

    def test_tau_zero_invariant_general_operators(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        A = a.dag() * a
        B = a + a.dag()
        expected = qt.expect(A * B, coh.proj())
        for reverse in (False, True):
            r = correlation_2op_1t(
                H, coh, [0.0], c_ops, A, B, reverse=reverse
            )
            assert np.isclose(r[0], expected, atol=1e-6)

    def test_solver_es_matches_me_diag(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taus = np.array([0.0, 0.4, 1.0])
        r_es = correlation_2op_1t(H, coh, taus, c_ops, a.dag(), a, solver="es")
        r_me = correlation_2op_1t(
            H, coh, taus, c_ops, a.dag(), a,
            solver="me", options={"method": "diag"},
        )
        np.testing.assert_allclose(r_es, r_me, atol=1e-4)

    def test_time_dependent_hamiltonian_args(self, osc):
        a, coh, c_ops = osc["a"], osc["coh"], osc["c_ops"]
        omega = osc["omega"]
        H_td = [a.dag() * a, "w"]
        taus = np.array([0.0, 0.5, 1.0])
        r_static = correlation_2op_1t(
            omega * a.dag() * a, coh, taus, c_ops, a.dag(), a
        )
        r_td = correlation_2op_1t(
            H_td, coh, taus, c_ops, a.dag(), a, args={"w": omega}
        )
        np.testing.assert_allclose(r_td, r_static, atol=1e-6)
        r_wrong = correlation_2op_1t(
            H_td, coh, taus, c_ops, a.dag(), a, args={"w": -omega}
        )
        assert not np.allclose(r_wrong, r_static)

    def test_qobjevo_inputs(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        taus = np.array([0.0, 0.3])
        r_plain = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        r_evo = correlation_2op_1t(
            qt.QobjEvo(H), coh, taus, [],
            qt.QobjEvo(a.dag()), qt.QobjEvo(a),
        )
        np.testing.assert_allclose(r_evo, r_plain, atol=1e-6)

    def test_operator_scaling(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        taus = np.array([0.0, 0.4])
        r = correlation_2op_1t(H, coh, taus, [], a.dag(), a)
        r_scaled = correlation_2op_1t(H, coh, taus, [], 2 * a.dag(), 3 * a)
        np.testing.assert_allclose(r_scaled, 6 * r, atol=1e-6)

    def test_taulist_accepts_list(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        r_list = correlation_2op_1t(H, coh, [0.0, 0.5], [], a.dag(), a)
        r_arr = correlation_2op_1t(H, coh, np.array([0.0, 0.5]), [], a.dag(), a)
        np.testing.assert_allclose(r_list, r_arr, atol=1e-9)

    def test_empty_taulist(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        r = correlation_2op_1t(H, coh, [], [], a.dag(), a)
        assert np.asarray(r).shape == (0,)

    def test_solver_mc_raises(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        with pytest.raises(ValueError, match="MC solver for correlation has been removed"):
            correlation_2op_1t(H, coh, [0.0], [], a.dag(), a, solver="mc")

    def test_invalid_map_raises(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        with pytest.raises(KeyError):
            correlation_2op_2t(
                H, coh, [0.0], [0.0], [], a.dag(), a, map="not_a_map"
            )


# ---------------------------------------------------------------------------
# correlation_2op_2t
# ---------------------------------------------------------------------------

class TestCorrelation2op2t:
    def test_free_oscillator_rows(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        omega, alpha = osc["omega"], osc["alpha"]
        tlist = np.array([0.0, 0.5, 1.0])
        taulist = np.array([0.0, 0.3, 0.8])
        corr_mat = correlation_2op_2t(H, coh, tlist, taulist, [], a.dag(), a)
        assert corr_mat.shape == (3, 3)
        expected_row = abs(alpha) ** 2 * np.exp(1j * omega * taulist)
        np.testing.assert_allclose(corr_mat, np.tile(expected_row, (3, 1)), atol=1e-6)

    def test_row0_equals_1t(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taulist = np.array([0.0, 0.3, 0.9])
        corr_mat = correlation_2op_2t(H, coh, [0.0], taulist, c_ops, a.dag(), a)
        one_t = correlation_2op_1t(H, coh, taulist, c_ops, a.dag(), a)
        np.testing.assert_allclose(corr_mat[0], one_t, atol=1e-6)

    def test_reverse_2t(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3])
        fwd = correlation_2op_2t(H, coh, tlist, taulist, [], a.dag(), a)
        rev = correlation_2op_2t(
            H, coh, tlist, taulist, [], a.dag(), a, reverse=True
        )
        np.testing.assert_allclose(rev, np.conj(fwd), atol=1e-6)

    def test_tlist_none_defaults_to_zero(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        taulist = np.array([0.0, 0.4])
        out = correlation_2op_2t(H, coh, None, taulist, [], a.dag(), a)
        assert out.shape == (1, 2)
        expected = correlation_2op_1t(H, coh, taulist, [], a.dag(), a)
        np.testing.assert_allclose(out[0], expected, atol=1e-6)

    def test_state0_none_steady_state(self, tls):
        H, c_ops, rho_ss = tls["H"], tls["c_ops"], tls["rho_ss"]
        sp, sm = tls["sp"], tls["sm"]
        tlist = np.array([0.0, 0.3])
        taulist = np.array([0.0, 0.4])
        out_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, sp, sm)
        out_rho = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, sp, sm)
        np.testing.assert_allclose(out_none, out_rho, atol=1e-6)
        # stationary steady state: rows are identical
        np.testing.assert_allclose(out_none[0], out_none[1], atol=1e-6)

    def test_nonstationary_rows_differ_and_manual_row(self, tls):
        H, c_ops, sp, sm = tls["H"], tls["c_ops"], tls["sp"], tls["sm"]
        psi = qt.basis(2, 0)
        tlist = np.array([0.0, 0.4, 1.0])
        taulist = np.array([0.0, 0.3, 0.8])
        out = correlation_2op_2t(H, psi, tlist, taulist, c_ops, sp, sm)
        assert not np.allclose(out[0], out[1])
        assert not np.allclose(out[1], out[2])
        # manually compute row 1 via quantum regression
        rho_t = qt.MESolver(H, c_ops).run(psi, tlist).states[1]
        solver = qt.MESolver(
            H, c_ops, options={"normalize_output": False, "progress_bar": False}
        )
        manual = solver.run(
            sm @ rho_t, taulist + tlist[1], e_ops=[sp]
        ).expect[0]
        np.testing.assert_allclose(out[1], manual, atol=1e-6)

    def test_max_t_plus_tau_zero_padding(self, tls):
        H, c_ops, sp, sm = tls["H"], tls["c_ops"], tls["sp"], tls["sm"]
        psi = qt.basis(2, 0)
        tlist = np.array([0.0, 0.4, 1.0])
        taulist = np.array([0.0, 0.3, 0.8])
        full = correlation_2op_2t(H, psi, tlist, taulist, c_ops, sp, sm)
        truncated = correlation_2op_2t(
            H, psi, tlist, taulist, c_ops, sp, sm, max_t_plus_tau=0.9
        )
        # t=0: 0 + {0,.3,.8} <= .9 -> all three
        np.testing.assert_allclose(truncated[0], full[0], atol=1e-12)
        # t=.4: .4+{.0,.3} <= .9, .4+.8=1.2 > .9 -> zero
        np.testing.assert_allclose(truncated[1, :2], full[1, :2], atol=1e-12)
        assert truncated[1, 2] == 0
        # t=1.0: max - t = -0.1 -> all skipped
        assert np.all(truncated[2] == 0)

    def test_max_t_plus_tau_boundary_inclusive(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        taulist = np.array([0.0, 0.5, 1.0])
        out = correlation_2op_2t(
            H, coh, [0.5], taulist, [], a.dag(), a, max_t_plus_tau=1.0
        )
        # 0.5 + 0.5 == max is included (searchsorted side='right')
        assert out[0, 0] != 0
        assert out[0, 1] != 0
        assert out[0, 2] == 0

    def test_max_t_plus_tau_all_skipped(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        out = correlation_2op_2t(
            H, coh, [0.5], [0.0, 0.5, 1.0], [], a.dag(), a,
            max_t_plus_tau=0.4,
        )
        assert np.all(out == 0)

    @pytest.mark.parametrize("map_name", ["serial", "serial_map"])
    def test_serial_map_alias(self, osc, map_name):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        taulist = np.array([0.0, 0.3])
        out = correlation_2op_2t(
            H, coh, [0.0, 0.4], taulist, [], a.dag(), a, map=map_name
        )
        expected = correlation_2op_2t(
            H, coh, [0.0, 0.4], taulist, [], a.dag(), a, map="serial"
        )
        np.testing.assert_allclose(out, expected, atol=1e-9)

    def test_map_kw_forwarded(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        out = correlation_2op_2t(
            H, coh, [0.0], [0.0, 0.3], [], a.dag(), a,
            map="serial", map_kw={"num_cpus": 1},
        )
        assert out.shape == (1, 2)


# ---------------------------------------------------------------------------
# correlation_3op_1t
# ---------------------------------------------------------------------------

class TestCorrelation3op1t:
    def test_free_oscillator_analytic(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        omega, alpha = osc["omega"], osc["alpha"]
        taus = np.array([0.0, 0.4, 1.2])
        out = correlation_3op_1t(H, coh, taus, [], None, a.dag(), a)
        expected = abs(alpha) ** 2 * np.exp(1j * omega * taus)
        np.testing.assert_allclose(out, expected, atol=1e-6)

    def test_none_and_one_identity_equivalence(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taus = np.array([0.0, 0.3, 0.8])
        out_none = correlation_3op_1t(H, coh, taus, c_ops, None, a.dag(), a)
        out_one = correlation_3op_1t(H, coh, taus, c_ops, 1, a.dag(), a)
        out_eye = correlation_3op_1t(H, coh, taus, c_ops, qt.qeye(osc["N"]), a.dag(), a)
        np.testing.assert_allclose(out_none, out_one, atol=1e-9)
        np.testing.assert_allclose(out_none, out_eye, atol=1e-9)

    def test_tau_zero_is_expectation(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        A, B, C = a, a.dag() * a, a.dag()
        out = correlation_3op_1t(H, coh, [0.0], c_ops, A, B, C)
        expected = qt.expect(A * B * C, coh.proj())
        assert np.isclose(out[0], expected, atol=1e-6)

    def test_photon_number_correlation(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        taus = np.array([0.0, 0.4, 1.0])
        out = correlation_3op_1t(H, coh, taus, [], None, a.dag() * a, None)
        expected = abs(osc["alpha"]) ** 2 * np.ones_like(taus, dtype=complex)
        np.testing.assert_allclose(out, expected, atol=1e-5)

    def test_state0_none(self, tls):
        H, c_ops, rho_ss = tls["H"], tls["c_ops"], tls["rho_ss"]
        sp, sm = tls["sp"], tls["sm"]
        taus = np.array([0.0, 0.3, 0.9])
        out_none = correlation_3op_1t(H, None, taus, c_ops, None, sp, sm)
        out_rho = correlation_3op_1t(H, rho_ss, taus, c_ops, None, sp, sm)
        np.testing.assert_allclose(out_none, out_rho, atol=1e-6)

    def test_matches_2op_1t_and_reverse(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taus = np.array([0.0, 0.4, 0.9])
        r2 = correlation_2op_1t(H, coh, taus, c_ops, a.dag(), a)
        r3 = correlation_3op_1t(H, coh, taus, c_ops, 1, a.dag(), a)
        np.testing.assert_allclose(r2, r3, atol=1e-6)
        r2_rev = correlation_2op_1t(H, coh, taus, c_ops, a.dag(), a, reverse=True)
        r3_rev = correlation_3op_1t(H, coh, taus, c_ops, a.dag(), a, 1)
        np.testing.assert_allclose(r2_rev, r3_rev, atol=1e-6)

    def test_es_solver(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taus = np.array([0.0, 0.4])
        out_me = correlation_3op_1t(H, coh, taus, c_ops, None, a.dag(), a)
        out_es = correlation_3op_1t(
            H, coh, taus, c_ops, None, a.dag(), a, solver="es"
        )
        np.testing.assert_allclose(out_me, out_es, atol=1e-4)

    def test_ket_input(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taus = np.array([0.0, 0.5])
        out_ket = correlation_3op_1t(H, coh, taus, c_ops, None, a.dag(), a)
        out_dm = correlation_3op_1t(
            H, coh.proj(), taus, c_ops, None, a.dag(), a
        )
        np.testing.assert_allclose(out_ket, out_dm, atol=1e-7)


# ---------------------------------------------------------------------------
# correlation_3op_2t
# ---------------------------------------------------------------------------

class TestCorrelation3op2t:
    def test_matches_2op_2t(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3, 0.9])
        out2 = correlation_2op_2t(H, coh, tlist, taulist, c_ops, a.dag(), a)
        out3 = correlation_3op_2t(H, coh, tlist, taulist, c_ops, 1, a.dag(), a)
        np.testing.assert_allclose(out2, out3, atol=1e-6)

    def test_tlist_none_defaults_to_zero(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        taulist = np.array([0.0, 0.3])
        out = correlation_3op_2t(H, coh, None, taulist, [], None, a.dag(), a)
        assert out.shape == (1, 2)
        expected = correlation_3op_1t(H, coh, taulist, [], None, a.dag(), a)
        np.testing.assert_allclose(out[0], expected, atol=1e-6)

    def test_state0_none_and_max_t_plus_tau(self, tls):
        H, c_ops = tls["H"], tls["c_ops"]
        sp, sm = tls["sp"], tls["sm"]
        tlist = np.array([0.0, 0.5])
        taulist = np.array([0.0, 0.4, 0.8])
        out_none = correlation_3op_2t(
            H, None, tlist, taulist, c_ops, sp.dag(), sp, sm
        )
        out_max = correlation_3op_2t(
            H, None, tlist, taulist, c_ops, sp.dag(), sp, sm,
            max_t_plus_tau=0.7,
        )
        # t=0: t+tau values 0, .4, .8 -> third one (.8 > .7) skipped
        np.testing.assert_allclose(out_max[0, :2], out_none[0, :2], atol=1e-12)
        assert out_max[0, 2] == 0
        # t=.5: max - t = .2 -> only tau=0 included
        np.testing.assert_allclose(out_max[1, 0], out_none[1, 0], atol=1e-12)
        assert np.all(out_max[1, 1:] == 0)

    def test_custom_map_receives_tasks(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        captured = {}

        def recording_map(fn, tasks, task_args, progress_bar=False,
                          progress_bar_kwargs=None, map_kw=None):
            captured["n_tasks"] = len(tasks)
            captured["map_kw"] = map_kw
            return [fn(task, *task_args) for task in tasks]

        import qutip.solver.parallel as par
        old = par._maps.get("_test_record_map")
        par._maps["_test_record_map"] = recording_map
        try:
            out = correlation_3op_2t(
                H, coh, [0.0], [0.0, 0.3], c_ops, None, a.dag(), a,
                map="_test_record_map", map_kw={"foo": "bar"},
            )
        finally:
            if old is None:
                par._maps.pop("_test_record_map", None)
            else:
                par._maps["_test_record_map"] = old
        assert captured["n_tasks"] == 1
        assert captured["map_kw"] == {"foo": "bar"}
        assert out.shape == (1, 2)


# ---------------------------------------------------------------------------
# coherence_function_g1 / g2
# ---------------------------------------------------------------------------

class TestCoherenceFunctions:
    def test_g1_coherent_state(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        omega = osc["omega"]
        taus = np.array([0.0, 0.3, 0.8])
        g1, G1 = coherence_function_g1(H, coh, taus, [], a)
        np.testing.assert_allclose(g1, np.exp(1j * omega * taus), atol=1e-6)
        np.testing.assert_allclose(
            G1, abs(osc["alpha"]) ** 2 * np.exp(1j * omega * taus), atol=1e-6
        )

    def test_g1_damped_coherent_normalization(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        alpha, kappa, omega = osc["alpha"], osc["kappa"], osc["omega"]
        taus = np.array([0.0, 0.4, 1.2])
        g1, G1 = coherence_function_g1(H, coh, taus, c_ops, a)
        expected_G1 = abs(alpha) ** 2 * np.exp(
            -(kappa / 2) * taus + 1j * omega * taus
        )
        np.testing.assert_allclose(G1, expected_G1, atol=1e-5)
        # Implementation divides by n[0]; for this initial state n(t) differs,
        # so verify the actual normalization used in the source:
        solver = qt.MESolver(H, c_ops)
        n = solver.run(coh, taus, e_ops=[a.dag() * a]).expect[0]
        np.testing.assert_allclose(g1, G1 / n[0], atol=1e-6)

    def test_g1_two_level_decay(self, tls):
        H, c_ops, sp = tls["H"], tls["c_ops"], tls["sp"]
        taus = np.array([0.0, 0.2, 0.6, 1.0])
        g1_exc, G1_exc = coherence_function_g1(H, None, taus, c_ops, sp)
        # steady state population n = 5/9 for H=Omega/2 sigma_x, gamma=0.5, Omega=1
        solver = qt.MESolver(H, c_ops)
        n = solver.run(tls["rho_ss"], taus, e_ops=[sp.dag() * sp]).expect[0]
        np.testing.assert_allclose(g1_exc, G1_exc / n[0], atol=1e-6)
        assert np.isclose(g1_exc[0], 1.0, atol=1e-6)

    def test_g1_None_matches_steady_state(self, tls):
        H, c_ops, sp, rho_ss = (
            tls["H"], tls["c_ops"], tls["sp"], tls["rho_ss"]
        )
        taus = np.array([0.0, 0.3, 0.8])
        g1_none, G1_none = coherence_function_g1(H, None, taus, c_ops, sp)
        g1_rho, G1_rho = coherence_function_g1(H, rho_ss, taus, c_ops, sp)
        np.testing.assert_allclose(g1_none, g1_rho, atol=1e-6)
        np.testing.assert_allclose(G1_none, G1_rho, atol=1e-6)

    def test_g1_steady_state_relation(self, tls):
        H, c_ops, sp, rho_ss = (
            tls["H"], tls["c_ops"], tls["sp"], tls["rho_ss"]
        )
        taus = np.array([0.0, 0.25, 0.5, 1.0])
        g1, G1 = coherence_function_g1(H, rho_ss, taus, c_ops, sp)
        direct = correlation_3op_1t(H, rho_ss, taus, c_ops, None, sp.dag(), sp)
        np.testing.assert_allclose(G1, direct, atol=1e-6)
        n0 = qt.expect(sp.dag() * sp, rho_ss)
        np.testing.assert_allclose(g1, G1 / n0, atol=1e-6)
        np.testing.assert_allclose(g1[0], 1.0, atol=1e-6)

    def test_g1_when_n0_zero_gives_nan(self, tls):
        # |0> has <sp^dag sp> = 0 at tau=0 and sp|0> = 0, so G1 = 0 and
        # g1 = 0 / 0 -> nan.
        H, c_ops, sp = tls["H"], tls["c_ops"], tls["sp"]
        taus = np.array([0.0, 0.5])
        with np.errstate(invalid="ignore", divide="ignore"):
            g1, G1 = coherence_function_g1(
                H, qt.basis(2, 0), taus, c_ops, sp
            )
        np.testing.assert_allclose(G1, 0, atol=1e-10)
        assert np.all(np.isnan(g1))

    def test_g1_es_and_diag_options(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taus = np.array([0.0, 0.4])
        g1_me, G1_me = coherence_function_g1(H, coh, taus, c_ops, a)
        g1_es, G1_es = coherence_function_g1(
            H, coh, taus, c_ops, a, solver="es"
        )
        g1_diag, G1_diag = coherence_function_g1(
            H, coh, taus, c_ops, a, options={"method": "diag"}
        )
        np.testing.assert_allclose(G1_es, G1_me, atol=1e-4)
        np.testing.assert_allclose(G1_diag, G1_me, atol=1e-4)
        np.testing.assert_allclose(g1_es, g1_me, atol=1e-4)

    def test_g2_coherent_state_ones(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taus = np.array([0.0, 0.4, 1.0])
        g2, G2 = coherence_function_g2(H, coh, taus, c_ops, a)
        np.testing.assert_allclose(g2, np.ones_like(taus), atol=1e-4)
        np.testing.assert_allclose(
            G2[0], abs(osc["alpha"]) ** 4, atol=1e-5
        )

    def test_g2_fock_two(self, osc):
        a, H = osc["a"], osc["H"]
        taus = np.array([0.0, 0.4, 1.0])
        psi2 = qt.fock(osc["N"], 2)
        g2, G2 = coherence_function_g2(H, psi2, taus, osc["c_ops"], a)
        # g2(0) = n(n-1)/n^2 = 2*1/4 = 0.5
        assert np.isclose(g2[0], 0.5, atol=1e-5)
        assert np.isclose(G2[0], 2.0, atol=1e-5)
        solver = qt.MESolver(H, osc["c_ops"])
        n = solver.run(psi2, taus, e_ops=[a.dag() * a]).expect[0]
        np.testing.assert_allclose(g2, G2 / (n[0] * n), atol=1e-5)

    def test_g2_fock_one_zero(self, osc):
        a = osc["a"]
        H = 0 * a.dag() * a
        taus = np.array([0.0, 0.5])
        g2, G2 = coherence_function_g2(
            H, qt.fock(osc["N"], 1), taus, osc["c_ops"], a
        )
        np.testing.assert_allclose(G2, 0, atol=1e-8)
        np.testing.assert_allclose(g2, 0, atol=1e-8)

    def test_g2_steady_state_relation(self, tls):
        H, c_ops, sp, rho_ss = (
            tls["H"], tls["c_ops"], tls["sp"], tls["rho_ss"]
        )
        taus = np.array([0.0, 0.25, 0.5, 1.0])
        g2, G2 = coherence_function_g2(H, rho_ss, taus, c_ops, sp)
        direct = correlation_3op_1t(
            H, rho_ss, taus, c_ops, sp.dag(), sp.dag() * sp, sp
        )
        np.testing.assert_allclose(G2, direct, atol=1e-6)
        n0 = qt.expect(sp.dag() * sp, rho_ss)
        np.testing.assert_allclose(g2, G2 / (n0 * n0), atol=1e-6)
        # two-level emitter at tau=0 has g2 = 0
        assert np.isclose(g2[0], 0.0, atol=1e-6)

    def test_g2_None_matches_steady_state(self, tls):
        H, c_ops, sp, rho_ss = (
            tls["H"], tls["c_ops"], tls["sp"], tls["rho_ss"]
        )
        taus = np.array([0.0, 0.4])
        g2_none, G2_none = coherence_function_g2(H, None, taus, c_ops, sp)
        g2_rho, G2_rho = coherence_function_g2(H, rho_ss, taus, c_ops, sp)
        np.testing.assert_allclose(g2_none, g2_rho, atol=1e-6)
        np.testing.assert_allclose(G2_none, G2_rho, atol=1e-6)

    def test_g2_es_solver(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taus = np.array([0.0, 0.4])
        g2_me, G2_me = coherence_function_g2(H, coh, taus, c_ops, a)
        g2_es, G2_es = coherence_function_g2(
            H, coh, taus, c_ops, a, solver="es"
        )
        np.testing.assert_allclose(G2_es, G2_me, atol=1e-4)
        np.testing.assert_allclose(g2_es, g2_me, atol=1e-4)


# ---------------------------------------------------------------------------
# _make_solver
# ---------------------------------------------------------------------------

class TestMakeSolver:
    def test_me_solver(self, osc):
        a, H, c_ops = osc["a"], osc["H"], osc["c_ops"]
        solver = corr._make_solver(H, c_ops, None, {"progress_bar": False}, "me")
        assert isinstance(solver, qt.MESolver)
        assert solver.options["progress_bar"] is False

    def test_es_solver_sets_diag_method(self, osc):
        a, H, c_ops = osc["a"], osc["H"], osc["c_ops"]
        solver = corr._make_solver(H, c_ops, None, {"method": "zvode"}, "es")
        assert isinstance(solver, qt.MESolver)
        assert solver.options["method"] == "diag"

    def test_mc_solver_raises(self, osc):
        a, H, c_ops = osc["a"], osc["H"], osc["c_ops"]
        with pytest.raises(ValueError, match="MC solver for correlation has been removed"):
            corr._make_solver(H, c_ops, None, None, "mc")

    def test_time_dependent_hamiltonian_with_args(self, osc):
        a, c_ops = osc["a"], osc["c_ops"]
        H_td = [a.dag() * a, "w"]
        solver = corr._make_solver(
            H_td, c_ops, {"w": 1.0}, {"progress_bar": False}, "me"
        )
        assert isinstance(solver, qt.MESolver)
        assert not solver.rhs.isconstant

    def test_time_dependent_diag_raises(self, osc):
        a, c_ops = osc["a"], osc["c_ops"]
        H_td = [a.dag() * a, "w"]
        with pytest.raises(ValueError, match="Hamiltonian system must be constant"):
            corr._make_solver(H_td, c_ops, {"w": 1.0}, {"method": "diag"}, "me")

    def test_unknown_solver_raises_unbound_local(self, osc):
        a, H, c_ops = osc["a"], osc["H"], osc["c_ops"]
        with pytest.raises(UnboundLocalError):
            corr._make_solver(H, c_ops, None, None, "bogus")


# ---------------------------------------------------------------------------
# correlation_3op dispatcher and solver type handling
# ---------------------------------------------------------------------------

class TestCorrelation3op:
    def test_ket_state_converted_to_density_matrix(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        me = qt.MESolver(H, c_ops)
        tlist = np.array([0.0, 0.3])
        taulist = np.array([0.0, 0.3])
        out_ket = correlation_3op(me, coh, tlist, taulist, None, a.dag(), a)
        out_dm = correlation_3op(
            qt.MESolver(H, c_ops), coh.proj(), tlist, taulist,
            None, a.dag(), a,
        )
        np.testing.assert_allclose(out_ket, out_dm, atol=1e-7)

    def test_default_operators_all_identity(self, osc):
        H, coh = osc["H"], osc["coh"]
        me = qt.MESolver(H, [])
        tlist = np.array([0.0, 0.3])
        taulist = np.array([0.0, 0.2])
        out = correlation_3op(me, coh, tlist, taulist)
        np.testing.assert_allclose(out, np.ones((2, 2)), atol=1e-8)

    def test_tau_zero_expectation(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        A, B, C = a, a.dag() * a, a.dag()
        me = qt.MESolver(H, c_ops)
        out = correlation_3op(me, coh, [0.0], [0.0], A, B, C)
        expected = (B * C * coh.proj() * A).tr()
        assert np.isclose(out[0, 0], expected, atol=1e-6)

    def test_mc_solver_raises_type_error(self, osc):
        a, H, c_ops = osc["a"], osc["H"], osc["c_ops"]
        mc = qt.MCSolver(H, c_ops)
        with pytest.raises(TypeError, match="Monte Carlo support for correlation was removed"):
            correlation_3op(mc, qt.fock(osc["N"], 2), [0.0], [0.0], None, a.dag(), a)

    def test_heom_solver_raises_type_error(self, osc):
        from qutip.solver.heom import DrudeLorentzBath
        from qutip.solver.heom.bofin_solvers import HEOMSolver

        a, H = osc["a"], osc["H"]
        bath = DrudeLorentzBath(a.dag() * a, lam=0.05, gamma=0.1, T=0.1, Nk=1)
        heom = HEOMSolver(H, bath, max_depth=1)
        with pytest.raises(TypeError, match="HEOM is not supported by correlation"):
            correlation_3op(heom, qt.fock(osc["N"], 2), [0.0], [0.0], None, a.dag(), a)

    def test_unsupported_solver_raises_type_error(self, osc):
        a = osc["a"]
        with pytest.raises(TypeError, match="Only solvers able to evolve density matrices"):
            correlation_3op(
                object(), qt.fock(osc["N"], 2), [0.0], [0.0], None, a.dag(), a
            )

    def test_brmesolver_supported(self, osc):
        from qutip.solver.brmesolve import BRSolver

        a, H = osc["a"], osc["H"]
        env = qt.DrudeLorentzEnvironment(T=0.1, lam=0.05, gamma=0.1)
        br = BRSolver(H, [(a.dag() * a, env)])
        psi = qt.fock(osc["N"], 2)
        out = correlation_3op(br, psi, [0.0], [0.0, 0.2], a, a.dag() * a, a.dag())
        assert out.shape == (1, 2)
        expected_tau0 = (a * (a.dag() * a) * a.dag() * psi.proj()).tr()
        assert np.isclose(out[0, 0], expected_tau0, atol=1e-6)

    def test_solver_options_restored_after_call(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        me = qt.MESolver(H, c_ops)
        before = me.options.copy()
        correlation_3op(
            me, coh, [0.0, 0.3], [0.0, 0.2], None, a.dag(), a
        )
        assert me.options == before
        assert me.options["normalize_output"] is True

    def test_solver_options_restored_with_progress_bar(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        me = qt.MESolver(H, c_ops, options={"progress_bar": False})
        correlation_3op(me, coh, [0.0], [0.0, 0.2], None, a.dag(), a)
        assert me.options["progress_bar"] is False
        assert me.options["normalize_output"] is True

    def test_max_t_plus_tau_shape_and_zeros(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        tlist = np.array([0.0, 1.0, 2.0])
        taulist = np.array([0.0, 0.5, 1.0])
        me = qt.MESolver(H, [])
        out = correlation_3op(
            me, coh, tlist, taulist, None, a.dag(), a, max_t_plus_tau=1.5
        )
        base_row = correlation_2op_1t(H, coh, taulist, [], a.dag(), a)
        np.testing.assert_allclose(out[0], base_row, atol=1e-5)
        np.testing.assert_allclose(out[1, :2], base_row[:2], atol=1e-5)
        assert out[1, 2] == 0
        assert np.all(out[2] == 0)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

class TestInternalHelpers:
    def test_corr_3op_1row_returns_padded_row(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        me = qt.MESolver(
            H, c_ops, options={"normalize_output": False, "progress_bar": False}
        )
        B = qt.QobjEvo(a.dag() * a)
        rho_mod = coh.proj()
        tau_shift = np.array([0.0, 0.2])
        row = corr._corr_3op_1row((rho_mod, tau_shift, 2), me, B, 4)
        assert row.shape == (4,)
        assert row.dtype == complex
        direct = me.run(rho_mod, tau_shift, e_ops=B).expect[0]
        np.testing.assert_allclose(row[:2], direct, atol=1e-8)
        assert np.all(row[2:] == 0)

    def test_corr_3op_1row_zero_compute(self, osc):
        a, H, c_ops = osc["a"], osc["H"], osc["c_ops"]
        me = qt.MESolver(H, c_ops)
        B = qt.QobjEvo(a.dag() * a)
        row = corr._corr_3op_1row((None, np.array([]), 0), me, B, 3)
        assert row.shape == (3,)
        assert row.dtype == complex
        assert np.all(row == 0)

    def test_correlation_3op_dm_forwards_tasks_and_disables_normalization(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        me = qt.MESolver(H, c_ops, options={"progress_bar": False})
        captured = {}

        def custom_map(fn, tasks, task_args, progress_bar=False,
                       progress_bar_kwargs=None, map_kw=None):
            captured["tasks"] = tasks
            captured["progress_bar"] = progress_bar
            captured["progress_bar_kwargs"] = progress_bar_kwargs
            captured["map_kw"] = map_kw
            captured["solver_normalize"] = task_args[0].options["normalize_output"]
            captured["solver_progress"] = task_args[0].options["progress_bar"]
            return [fn(task, *task_args) for task in tasks]

        eye = qt.QobjEvo(qt.qeye(osc["N"]))
        out = corr._correlation_3op_dm(
            me, qt.fock(osc["N"], 2),
            [0.0, 0.4],
            np.array([0.0, 0.2]),
            eye, qt.QobjEvo(a.dag() * a), eye,
            map_func=custom_map, map_kw={"any": 1},
        )
        assert out.shape == (2, 2)
        assert out.dtype == complex
        assert len(captured["tasks"]) == 2
        # second task shifted by t=0.4
        np.testing.assert_allclose(captured["tasks"][1][1], np.array([0.4, 0.6]))
        assert captured["tasks"][1][2] == 2
        assert captured["solver_normalize"] is False
        assert captured["solver_progress"] is False
        assert captured["map_kw"] == {"any": 1}
        # options restored afterwards
        assert me.options["normalize_output"] is True
        assert me.options["progress_bar"] is False

    def test_correlation_3op_dm_restores_options_on_error(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        me = qt.MESolver(H, c_ops)
        before = me.options.copy()

        def failing_map(*args, **kwargs):
            raise RuntimeError("map failed")

        eye = qt.QobjEvo(qt.qeye(osc["N"]))
        with pytest.raises(RuntimeError, match="map failed"):
            corr._correlation_3op_dm(
                me, coh, [0.0], np.array([0.0]), eye, eye, eye,
                map_func=failing_map,
            )
        assert me.options == before
        assert me.options["normalize_output"] is True

    def test_correlation_3op_dm_task_shifts_and_truncation(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        me = qt.MESolver(H, c_ops)
        captured = {}

        def custom_map(fn, tasks, task_args, progress_bar=False,
                       progress_bar_kwargs=None, map_kw=None):
            captured["tasks"] = tasks
            return [fn(task, *task_args) for task in tasks]

        eye = qt.QobjEvo(qt.qeye(osc["N"]))
        taulist = np.array([0.0, 0.3, 0.7])
        corr._correlation_3op_dm(
            me, coh, [0.0, 0.5], taulist, eye, eye, eye,
            max_t_plus_tau=0.8, map_func=custom_map,
        )
        tasks = captured["tasks"]
        assert tasks[0][2] == 3
        np.testing.assert_allclose(tasks[0][1], taulist)
        assert tasks[1][2] == 2
        np.testing.assert_allclose(tasks[1][1], taulist[:2] + 0.5)


# ---------------------------------------------------------------------------
# Additional behavioral refinements
# ---------------------------------------------------------------------------

class TestTwoTimeAnalyticAndConsistency:
    def test_damped_oscillator_two_time_analytic(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        alpha, omega, kappa = osc["alpha"], osc["omega"], osc["kappa"]
        tlist = np.array([0.0, 0.4, 1.0])
        taulist = np.array([0.0, 0.3, 0.8])
        out = correlation_2op_2t(H, coh, tlist, taulist, c_ops, a.dag(), a)
        expected = (
            abs(alpha) ** 2
            * np.exp(-kappa * tlist[:, None])
            * np.exp(-kappa * taulist[None, :] / 2
                     + 1j * omega * taulist[None, :])
        )
        np.testing.assert_allclose(out, expected, atol=1e-5)

    def test_damped_oscillator_two_time_reverse_analytic(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        alpha, omega, kappa = osc["alpha"], osc["omega"], osc["kappa"]
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3, 0.8])
        out = correlation_2op_2t(
            H, coh, tlist, taulist, c_ops, a.dag(), a, reverse=True
        )
        expected = (
            abs(alpha) ** 2
            * np.exp(-kappa * tlist[:, None])
            * np.exp(-kappa * taulist[None, :] / 2
                     - 1j * omega * taulist[None, :])
        )
        np.testing.assert_allclose(out, expected, atol=1e-5)

    def test_two_time_reverse_matches_3op_nonstationary(self, tls):
        H, c_ops, sp, sm = tls["H"], tls["c_ops"], tls["sp"], tls["sm"]
        psi = qt.basis(2, 0)
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3, 0.7])
        rev = correlation_2op_2t(
            H, psi, tlist, taulist, c_ops, sp, sm, reverse=True
        )
        three = correlation_3op_2t(
            H, psi, tlist, taulist, c_ops, sp, sm, 1
        )
        np.testing.assert_allclose(rev, three, atol=1e-6)

    def test_linearity_in_state0(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taus = np.array([0.0, 0.4, 1.0])
        full = correlation_2op_1t(H, coh.proj(), taus, c_ops, a.dag(), a)
        scaled = correlation_2op_1t(
            H, 0.25 * coh.proj(), taus, c_ops, a.dag(), a
        )
        np.testing.assert_allclose(scaled, 0.25 * full, atol=1e-6)


class TestOperatorDefaultsAndOmissions:
    def test_missing_b_operator_uses_identity(self, osc):
        a, H, coh = osc["a"], osc["H"], osc["coh"]
        me = qt.MESolver(H, [])
        taulist = np.array([0.0, 0.3])
        out = correlation_3op(me, coh, [0.0, 0.4], taulist,
                              a.dag(), None, a)
        np.testing.assert_allclose(out, abs(osc["alpha"]) ** 2, atol=1e-5)

    def test_only_identity_operators_gives_one(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        me = qt.MESolver(H, c_ops)
        taulist = np.array([0.0, 0.4])
        out = correlation_3op(me, coh, [0.0], taulist, None, None, None)
        # <I> = Tr(rho) = 1 (normalization disabled but trace is conserved)
        np.testing.assert_allclose(out, 1.0, atol=1e-6)

    def test_operator_none_and_identity_equivalence_2t(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        tlist = np.array([0.0, 0.4])
        taulist = np.array([0.0, 0.3])
        out_none = correlation_3op_2t(
            H, coh, tlist, taulist, c_ops, None, a.dag(), a
        )
        out_one = correlation_3op_2t(
            H, coh, tlist, taulist, c_ops, 1, a.dag(), a
        )
        np.testing.assert_allclose(out_none, out_one, atol=1e-9)

    def test_photon_number_only_measurement_1t_2t_rows(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        taulist = np.array([0.0, 0.4, 0.8])
        one_t = correlation_3op_1t(
            H, coh, taulist, c_ops, None, a.dag() * a, None
        )
        two_t = correlation_3op_2t(
            H, coh, [0.0, 0.4], taulist, c_ops, None, a.dag() * a, None
        )
        np.testing.assert_allclose(two_t[0], one_t, atol=1e-6)
        assert not np.allclose(two_t[1], one_t)


class TestTimeDependentArgsConsistency:
    def test_3op_1t_args(self, osc):
        a, coh, c_ops = osc["a"], osc["coh"], osc["c_ops"]
        omega = osc["omega"]
        taus = np.array([0.0, 0.5, 1.0])
        H_td = [a.dag() * a, "w"]
        static = correlation_3op_1t(
            omega * a.dag() * a, coh, taus, c_ops, None, a.dag(), a
        )
        td = correlation_3op_1t(
            H_td, coh, taus, c_ops, None, a.dag(), a, args={"w": omega}
        )
        np.testing.assert_allclose(td, static, atol=1e-6)

    def test_3op_2t_args(self, osc):
        a, coh, c_ops = osc["a"], osc["coh"], osc["c_ops"]
        omega = osc["omega"]
        tlist = np.array([0.0, 0.4])
        taus = np.array([0.0, 0.3, 0.8])
        H_td = [a.dag() * a, "w"]
        static = correlation_3op_2t(
            omega * a.dag() * a, coh, tlist, taus, c_ops,
            None, a.dag(), a,
        )
        td = correlation_3op_2t(
            H_td, coh, tlist, taus, c_ops, None, a.dag(), a,
            args={"w": omega},
        )
        np.testing.assert_allclose(td, static, atol=1e-6)

    def test_2op_2t_args(self, osc):
        a, coh, c_ops = osc["a"], osc["coh"], osc["c_ops"]
        omega = osc["omega"]
        tlist = np.array([0.0, 0.4])
        taus = np.array([0.0, 0.3, 0.8])
        H_td = [a.dag() * a, "w"]
        static = correlation_2op_2t(
            omega * a.dag() * a, coh, tlist, taus, c_ops, a.dag(), a
        )
        td = correlation_2op_2t(
            H_td, coh, tlist, taus, c_ops, a.dag(), a, args={"w": omega}
        )
        np.testing.assert_allclose(td, static, atol=1e-6)

    def test_g1_g2_args(self, osc):
        a, coh, c_ops = osc["a"], osc["coh"], osc["c_ops"]
        omega = osc["omega"]
        taus = np.array([0.0, 0.3, 0.8])
        H_td = [a.dag() * a, "w"]
        H_static = omega * a.dag() * a
        g1_s, G1_s = coherence_function_g1(H_static, coh, taus, c_ops, a)
        g1_td, G1_td = coherence_function_g1(
            H_td, coh, taus, c_ops, a, args={"w": omega}
        )
        np.testing.assert_allclose(g1_td, g1_s, atol=1e-6)
        np.testing.assert_allclose(G1_td, G1_s, atol=1e-6)
        g2_s, G2_s = coherence_function_g2(H_static, coh, taus, c_ops, a)
        g2_td, G2_td = coherence_function_g2(
            H_td, coh, taus, c_ops, a, args={"w": omega}
        )
        np.testing.assert_allclose(g2_td, g2_s, atol=1e-6)
        np.testing.assert_allclose(G2_td, G2_s, atol=1e-6)


class TestInternalMapForwarding:
    def test_progress_bar_value_forwarded_and_solver_disabled(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        me = qt.MESolver(H, c_ops, options={"progress_bar": "True-ish"})
        captured = {}

        def custom_map(fn, tasks, task_args, progress_bar=False,
                       progress_bar_kwargs=None, map_kw=None):
            captured["progress_bar"] = progress_bar
            captured["progress_bar_kwargs"] = progress_bar_kwargs
            captured["solver_normalize"] = task_args[0].options["normalize_output"]
            captured["solver_progress"] = task_args[0].options["progress_bar"]
            return [fn(task, *task_args) for task in tasks]

        eye = qt.QobjEvo(qt.qeye(osc["N"]))
        out = corr._correlation_3op_dm(
            me, coh, np.array([0.0]), np.array([0.0, 0.2]),
            eye, eye, eye, map_func=custom_map,
        )
        assert out.shape == (1, 2)
        assert captured["progress_bar"] == "True-ish"
        assert captured["progress_bar_kwargs"] == me.options["progress_kwargs"]
        assert captured["solver_normalize"] is False
        assert captured["solver_progress"] is False
        # The original user option is restored after the computation.
        assert me.options["progress_bar"] == "True-ish"
        assert me.options["normalize_output"] is True


class TestCoherenceExtra:
    def test_g1_tau_zero_is_one_for_nonzero_state(self, tls):
        H, c_ops, sp = tls["H"], tls["c_ops"], tls["sp"]
        g1, G1 = coherence_function_g1(
            H, tls["rho_ss"], np.array([0.0, 0.5]), c_ops, sp
        )
        assert np.isclose(g1[0], 1.0, atol=1e-6)
        assert np.isclose(G1[0], qt.expect(sp.dag() * sp, tls["rho_ss"]),
                          atol=1e-6)

    def test_g2_negative_correlation_impossible_sign(self, tls):
        # G2 values should be real and non-negative for this stationary setup.
        H, c_ops, sp = tls["H"], tls["c_ops"], tls["sp"]
        _, G2 = coherence_function_g2(
            H, None, np.array([0.0, 0.3, 0.8]), c_ops, sp
        )
        assert np.all(np.isreal(G2))
        assert np.all(G2.real >= -1e-8)
        assert np.all(G2[1:].real > 0)

    def test_g1_scalar_tau_raises(self, osc):
        a, H, coh, c_ops = osc["a"], osc["H"], osc["coh"], osc["c_ops"]
        with pytest.raises(TypeError):
            coherence_function_g1(H, coh, 0.5, c_ops, a)
