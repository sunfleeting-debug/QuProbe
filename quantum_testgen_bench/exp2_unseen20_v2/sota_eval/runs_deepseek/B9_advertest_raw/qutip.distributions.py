# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.distributions import Distribution, TwoModeQuadratureCorrelation, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def test_distribution_init_defaults_s0_1():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_init_with_data_s0_2():
    data = np.array([1.0, 2.0, 3.0])
    xvecs = [np.linspace(-1, 1, 3)]
    xlabels = ['x']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert d.data is data
    assert d.xvecs is xvecs
    assert d.xlabels is xlabels

def test_distribution_marginal_1d_s0_3():
    data = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    xvecs = [np.linspace(-1, 1, 3), np.linspace(-1, 1, 2)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m = d.marginal(dim=0)
    assert isinstance(m, Distribution)
    np.testing.assert_allclose(m.data, data.mean(axis=0))
    assert len(m.xvecs) == 1
    np.testing.assert_allclose(m.xvecs[0], xvecs[0])
    assert m.xlabels == [xlabels[0]]

def test_distribution_marginal_dim1_s0_4():
    data = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    xvecs = [np.linspace(-1, 1, 3), np.linspace(-1, 1, 2)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m = d.marginal(dim=1)
    np.testing.assert_allclose(m.data, data.mean(axis=1))
    np.testing.assert_allclose(m.xvecs[0], xvecs[1])
    assert m.xlabels == [xlabels[1]]

def test_distribution_project_1d_s0_5():
    data = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    xvecs = [np.linspace(-1, 1, 3), np.linspace(-1, 1, 2)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p = d.project(dim=0)
    np.testing.assert_allclose(p.data, data.max(axis=0))
    assert p.xlabels == [xlabels[0]]

def test_distribution_project_dim1_s0_6():
    data = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    xvecs = [np.linspace(-1, 1, 3), np.linspace(-1, 1, 2)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p = d.project(dim=1)
    np.testing.assert_allclose(p.data, data.max(axis=1))
    assert p.xlabels == [xlabels[1]]

def test_distribution_visualize_unsupported_dimension_s0_7():
    d = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.linspace(0, 1, 2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        d.visualize()

@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib not installed')
def test_distribution_visualize_1d_s0_8():
    data = np.array([1.0, 2.0, 3.0])
    xvecs = [np.linspace(-1, 1, 3)]
    xlabels = ['x']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig, ax = d.visualize()
    assert fig is not None
    assert ax is not None
    plt.close(fig)

@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib not installed')
def test_distribution_visualize_2d_colormap_s0_9():
    data = np.random.RandomState(0).rand(4, 4)
    xvecs = [np.linspace(-1, 1, 4), np.linspace(-1, 1, 4)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig, ax = d.visualize(style='colormap')
    assert fig is not None
    assert ax is not None
    plt.close(fig)

@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib not installed')
def test_distribution_visualize_2d_surface_s0_10():
    data = np.random.RandomState(0).rand(4, 4)
    xvecs = [np.linspace(-1, 1, 4), np.linspace(-1, 1, 4)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig, ax = d.visualize(style='surface')
    assert fig is not None
    assert ax is not None
    plt.close(fig)

def test_twomode_init_defaults_s0_11():
    t = TwoModeQuadratureCorrelation()
    assert t.theta1 == 0.0
    assert t.theta2 == 0.0
    assert len(t.xvecs) == 2
    assert t.xvecs[0].shape == (250,)
    assert t.xvecs[1].shape == (250,)
    assert not hasattr(t, 'data') or t.data is None

def test_twomode_init_custom_extent_steps_s0_12():
    t = TwoModeQuadratureCorrelation(extent=[[-2, 2], [-3, 3]], steps=10)
    assert t.xvecs[0].shape == (10,)
    assert t.xvecs[1].shape == (10,)
    np.testing.assert_allclose(t.xvecs[0][0], -2)
    np.testing.assert_allclose(t.xvecs[0][-1], 2)
    np.testing.assert_allclose(t.xvecs[1][0], -3)
    np.testing.assert_allclose(t.xvecs[1][-1], 3)

def test_twomode_update_psi_vacuum_s0_13():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    t = TwoModeQuadratureCorrelation(state=psi, extent=[[-2, 2], [-2, 2]], steps=20)
    assert t.data is not None
    assert t.data.shape == (20, 20)
    assert np.all(t.data >= 0)

def test_twomode_update_rho_vacuum_s0_14():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    rho = qutip.ket2dm(psi)
    t = TwoModeQuadratureCorrelation(state=rho, extent=[[-2, 2], [-2, 2]], steps=20)
    assert t.data is not None
    assert t.data.shape == (20, 20)

def test_twomode_update_psi_matches_rho_s0_15():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    rho = qutip.ket2dm(psi)
    t_psi = TwoModeQuadratureCorrelation(state=psi, extent=[[-2, 2], [-2, 2]], steps=15)
    t_rho = TwoModeQuadratureCorrelation(state=rho, extent=[[-2, 2], [-2, 2]], steps=15)
    np.testing.assert_allclose(t_psi.data, t_rho.data, atol=1e-10)

def test_twomode_update_psi_with_theta_s0_16():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    t = TwoModeQuadratureCorrelation(state=psi, theta1=0.5, theta2=0.7, extent=[[-2, 2], [-2, 2]], steps=10)
    assert t.theta1 == 0.5
    assert t.theta2 == 0.7
    assert t.data.shape == (10, 10)

def test_twomode_update_psi_excited_s0_17():
    psi = qutip.tensor(qutip.basis(3, 1), qutip.basis(3, 2))
    t = TwoModeQuadratureCorrelation(state=psi, extent=[[-3, 3], [-3, 3]], steps=15)
    assert t.data.shape == (15, 15)
    assert np.all(t.data >= 0)

def test_twomode_update_rho_excited_s0_18():
    psi = qutip.tensor(qutip.basis(3, 1), qutip.basis(3, 2))
    rho = qutip.ket2dm(psi)
    t = TwoModeQuadratureCorrelation(state=rho, extent=[[-3, 3], [-3, 3]], steps=15)
    assert t.data.shape == (15, 15)

def test_ho_wavefunction_init_defaults_s0_19():
    h = HarmonicOscillatorWaveFunction()
    assert h.omega == 1.0
    assert len(h.xvecs) == 1
    assert h.xvecs[0].shape == (250,)
    assert not hasattr(h, 'data') or h.data is None

def test_ho_wavefunction_init_custom_s0_20():
    h = HarmonicOscillatorWaveFunction(omega=2.0, extent=[-3, 3], steps=50)
    assert h.omega == 2.0
    assert h.xvecs[0].shape == (50,)
    np.testing.assert_allclose(h.xvecs[0][0], -3)
    np.testing.assert_allclose(h.xvecs[0][-1], 3)

def test_ho_wavefunction_update_ground_state_s0_21():
    psi = qutip.basis(5, 0)
    h = HarmonicOscillatorWaveFunction(psi=psi, extent=[-5, 5], steps=100)
    assert h.data is not None
    assert h.data.shape == (100,)
    assert h.data.dtype == complex

def test_ho_wavefunction_update_excited_state_s0_22():
    psi = qutip.basis(5, 2)
    h = HarmonicOscillatorWaveFunction(psi=psi, extent=[-5, 5], steps=100)
    assert h.data.shape == (100,)

def test_ho_wavefunction_update_superposition_s0_23():
    psi = (qutip.basis(5, 0) + qutip.basis(5, 1)).unit()
    h = HarmonicOscillatorWaveFunction(psi=psi, extent=[-5, 5], steps=100)
    assert h.data.shape == (100,)

def test_ho_wavefunction_omega_scaling_s0_24():
    psi = qutip.basis(5, 0)
    h1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=50)
    h2 = HarmonicOscillatorWaveFunction(psi=psi, omega=16.0, extent=[-5, 5], steps=50)
    np.testing.assert_allclose(h2.data, 2.0 * h1.data, atol=1e-10)

def test_ho_prob_init_defaults_s0_25():
    h = HarmonicOscillatorProbabilityFunction()
    assert h.omega == 1.0
    assert len(h.xvecs) == 1
    assert h.xvecs[0].shape == (250,)
    assert not hasattr(h, 'data') or h.data is None

def test_ho_prob_init_custom_s0_26():
    h = HarmonicOscillatorProbabilityFunction(omega=3.0, extent=[-2, 2], steps=40)
    assert h.omega == 3.0
    assert h.xvecs[0].shape == (40,)

def test_ho_prob_update_ket_s0_27():
    psi = qutip.basis(5, 0)
    h = HarmonicOscillatorProbabilityFunction(rho=psi, extent=[-5, 5], steps=100)
    assert h.data is not None
    assert h.data.shape == (100,)

def test_ho_prob_update_rho_s0_28():
    psi = qutip.basis(5, 1)
    rho = qutip.ket2dm(psi)
    h = HarmonicOscillatorProbabilityFunction(rho=rho, extent=[-5, 5], steps=100)
    assert h.data.shape == (100,)

def test_ho_prob_ket_matches_rho_s0_29():
    psi = qutip.basis(5, 2)
    rho = qutip.ket2dm(psi)
    h_ket = HarmonicOscillatorProbabilityFunction(rho=psi, extent=[-5, 5], steps=80)
    h_rho = HarmonicOscillatorProbabilityFunction(rho=rho, extent=[-5, 5], steps=80)
    np.testing.assert_allclose(h_ket.data, h_rho.data, atol=1e-10)

def test_ho_prob_update_excited_s0_30():
    psi = qutip.basis(6, 3)
    h = HarmonicOscillatorProbabilityFunction(rho=psi, extent=[-5, 5], steps=100)
    assert h.data.shape == (100,)
    assert np.all(h.data.real >= -1e-12)

# === Segment 1 ===
def test_visualize_zero_dimensions_raises_not_implemented_s1_1():
    import qutip
    import pytest
    d = qutip.distributions.Distribution(data=[1, 2, 3], xvecs=[], xlabels=[])
    with pytest.raises(NotImplementedError):
        d.visualize()

# === Segment 2 ===
def test_ho_wavefunction_excited_state_normalization_s0_31_s2_1():
    import qutip
    import numpy as np
    from scipy.special import factorial
    psi = qutip.basis(5, 2)
    h = qutip.distributions.HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=200)
    x = h.xvecs[0]
    norm = np.trapezoid(np.abs(h.data) ** 2, x)
    np.testing.assert_allclose(norm, 1.0, atol=0.001)
    expected_at_zero = -1.0 / np.sqrt(2.0) * (1.0 / np.pi) ** 0.25
    idx_zero = np.argmin(np.abs(x))
    np.testing.assert_allclose(h.data[idx_zero].real, expected_at_zero, atol=0.001)

# === Segment 3 ===
def test_ho_wavefunction_two_mode_correlation_normalization_s0_32_s3_1():
    import qutip
    import numpy as np
    state = qutip.tensor(qutip.basis(3, 0), qutip.basis(3, 1))
    corr = qutip.distributions.TwoModeQuadratureCorrelation(state=state, theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=60)
    x = corr.xvecs[0]
    y = corr.xvecs[1]
    integral = np.trapezoid(np.trapezoid(corr.data.real, y, axis=1), x)
    np.testing.assert_allclose(integral, 1.0, atol=0.01)

# === Segment 4 ===
def test_two_mode_quadrature_correlation_offdiagonal_terms_s0_33_s4_1():
    import qutip
    import numpy as np
    from scipy.special import hermite, factorial
    from numpy import pi, exp, sqrt
    state = (qutip.tensor(qutip.basis(3, 0), qutip.basis(3, 1)) + qutip.tensor(qutip.basis(3, 1), qutip.basis(3, 0))).unit()
    corr = qutip.distributions.TwoModeQuadratureCorrelation(state=state, theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=40)
    xvec = corr.xvecs[0]
    yvec = corr.xvecs[1]
    rho = state if state.isoper else qutip.ket2dm(state)
    rho_full = rho.full()
    expected = np.zeros((len(xvec), len(yvec)), dtype=complex)
    for m in range(rho.shape[0]):
        for n in range(rho.shape[1]):
            if abs(rho_full[m, n]) < 1e-14:
                continue
            k_n = 1.0 / sqrt(2.0 ** n * factorial(n) * sqrt(pi)) * hermite(n)(xvec) * exp(-xvec ** 2 / 2.0)
            k_m = 1.0 / sqrt(2.0 ** m * factorial(m) * sqrt(pi)) * hermite(m)(yvec) * exp(-yvec ** 2 / 2.0)
            expected += np.outer(k_n, k_m) * rho_full[m, n]
    np.testing.assert_allclose(corr.data, expected, atol=1e-10)

# === Segment 5 ===
def test_figure_annotation_resolves_to_matplotlib_figure_s5_1():
    import qutip.distributions as dist
    ann = dist.Distribution.visualize.__annotations__
    assert ann['fig'] is dist.Figure
    assert ann['return'] == tuple[dist.Figure, dist.Axes]

# === Segment 6 ===
def test_axes_import_identity_and_annotation_s6_1():
    import qutip.distributions as dist
    ann = dist.Distribution.visualize.__annotations__
    assert ann['ax'] is dist.Axes
    assert ann['return'] == tuple[dist.Figure, dist.Axes]

# === Segment 7 ===
def test_colormap_import_statement_has_no_redundant_alias_s7_1():
    import inspect
    import qutip.distributions as dist
    src = inspect.getsource(dist)
    assert 'from matplotlib.colors import Colormap\n' in src
    assert 'from matplotlib.colors import Colormap as Colormap' not in src
    assert hasattr(dist, 'Colormap')

# === Segment 8 ===
def test_axes3d_import_statement_has_no_redundant_alias_s8_1():
    import inspect
    import qutip.distributions as dist
    src = inspect.getsource(dist)
    assert 'from mpl_toolkits.mplot3d import Axes3D\n' in src
    assert 'from mpl_toolkits.mplot3d import Axes3D as Axes3D' not in src

# === Segment 9 ===
def test_visualize_2d_surface_style_dispatches_to_surface_s9_1():
    import qutip
    import numpy as np
    x = np.linspace(-2, 2, 20)
    y = np.linspace(-2, 2, 20)
    data = np.outer(x, y)
    dist = qutip.distributions.Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])
    calls = []
    orig_colormap = qutip.distributions.Distribution._visualize_2d_colormap
    orig_surface = qutip.distributions.Distribution._visualize_2d_surface

    def fake_colormap(self, *args, **kwargs):
        calls.append('colormap')
        return 'colormap-result'

    def fake_surface(self, *args, **kwargs):
        calls.append('surface')
        return 'surface-result'
    qutip.distributions.Distribution._visualize_2d_colormap = fake_colormap
    qutip.distributions.Distribution._visualize_2d_surface = fake_surface
    try:
        result = dist.visualize(style='surface')
    finally:
        qutip.distributions.Distribution._visualize_2d_colormap = orig_colormap
        qutip.distributions.Distribution._visualize_2d_surface = orig_surface
    assert calls == ['surface'], f'Expected surface dispatch, got {calls}'
    assert result == 'surface-result'

# === Segment 10 ===
def test_visualize_1d_uses_default_figsize_when_not_specified_s10_1():
    import qutip
    import numpy as np
    x = np.linspace(-2, 2, 20)
    data = np.exp(-x ** 2)
    dist = qutip.distributions.Distribution(data=data, xvecs=[x], xlabels=['x'])
    recorded = {}
    orig_1d = qutip.distributions.Distribution._visualize_1d

    def fake_1d(self, *args, **kwargs):
        recorded['figsize'] = kwargs.get('figsize', 'MISSING')
        return '1d-result'
    qutip.distributions.Distribution._visualize_1d = fake_1d
    try:
        result = dist.visualize()
    finally:
        qutip.distributions.Distribution._visualize_1d = orig_1d
    assert result == '1d-result'
    assert recorded['figsize'] == (8, 6)
    recorded.clear()
    qutip.distributions.Distribution._visualize_1d = fake_1d
    try:
        dist.visualize(figsize=(4, 3))
    finally:
        qutip.distributions.Distribution._visualize_1d = orig_1d
    assert recorded['figsize'] == (4, 3), f"figsize was not forwarded: got {recorded['figsize']!r}"

# === Segment 11 ===
def test_visualize_1d_creates_fig_when_only_ax_given_s11_1():
    import qutip
    import numpy as np
    x = np.linspace(-2, 2, 20)
    data = np.exp(-x ** 2)
    dist = qutip.distributions.Distribution(data=data, xvecs=[x], xlabels=['x'])

    class SentinelAx:

        def __init__(self):
            self.plot_called = False
            self.xlabel = None
            self.ylabel = None

        def plot(self, *args, **kwargs):
            self.plot_called = True
            return []

        def set_xlabel(self, *args, **kwargs):
            self.xlabel = args[0] if args else None

        def set_ylabel(self, *args, **kwargs):
            self.ylabel = args[0] if args else None
    sentinel = SentinelAx()
    import qutip.distributions as dist_mod
    created = {'subplots_called': False}

    class FakePlt:

        @staticmethod
        def subplots(*args, **kwargs):
            created['subplots_called'] = True
            return ('FAKE_FIG', 'FAKE_AX')
    orig_plt = getattr(dist_mod, 'plt', None)
    dist_mod.plt = FakePlt
    try:
        returned_fig, returned_ax = dist._visualize_1d(ax=sentinel)
    finally:
        if orig_plt is not None:
            dist_mod.plt = orig_plt
    assert sentinel.plot_called, 'Original code should use the provided ax when only ax is given'
    assert returned_ax is sentinel, 'Original code should return the provided ax when only ax is given'
    assert not created['subplots_called'], 'Original code should not create a new figure when ax is provided'

# === Segment 12 ===
def test_visualize_1d_uses_provided_fig_and_ax_s12_1():
    import qutip
    import numpy as np
    import qutip.distributions as dist_mod
    x = np.linspace(-2, 2, 20)
    data = np.exp(-x ** 2)
    dist = qutip.distributions.Distribution(data=data, xvecs=[x], xlabels=['x'])

    class SentinelAx:

        def __init__(self):
            self.plot_called = False

        def plot(self, *args, **kwargs):
            self.plot_called = True
            return []

        def set_xlabel(self, *args, **kwargs):
            pass

        def set_ylabel(self, *args, **kwargs):
            pass
    sentinel_ax = SentinelAx()
    sentinel_fig = object()
    created = {'subplots_called': False}

    class FakePlt:

        @staticmethod
        def subplots(*args, **kwargs):
            created['subplots_called'] = True
            return ('FAKE_FIG', 'FAKE_AX')
    orig_plt = getattr(dist_mod, 'plt', None)
    dist_mod.plt = FakePlt
    try:
        returned_fig, returned_ax = dist._visualize_1d(fig=sentinel_fig, ax=sentinel_ax)
    finally:
        if orig_plt is not None:
            dist_mod.plt = orig_plt
    assert sentinel_ax.plot_called, 'Original code should use the provided ax when both fig and ax are given'
    assert returned_ax is sentinel_ax, 'Original code should return the provided ax when both fig and ax are given'
    assert returned_fig is sentinel_fig, 'Original code should return the provided fig when both fig and ax are given'
    assert not created['subplots_called'], 'Original code should not create a new figure when both fig and ax are given'

# === Segment 13 ===
def test_visualize_1d_plots_real_part_not_imag_s13_1():
    import qutip
    import numpy as np
    import qutip.distributions as dist_mod
    x = np.linspace(-2, 2, 20)
    data = np.exp(-x ** 2) + 1j * np.sin(x)
    dist = qutip.distributions.Distribution(data=data, xvecs=[x], xlabels=['x'])
    captured = {}

    class SentinelAx:

        def plot(self, *args, **kwargs):
            captured['y'] = np.asarray(args[1])
            return []

        def set_xlabel(self, *args, **kwargs):
            pass

        def set_ylabel(self, *args, **kwargs):
            pass
    sentinel_ax = SentinelAx()
    sentinel_fig = object()
    returned_fig, returned_ax = dist._visualize_1d(fig=sentinel_fig, ax=sentinel_ax)
    assert 'y' in captured, 'ax.plot should have been called'
    np.testing.assert_allclose(captured['y'], data.real)
    assert not np.allclose(captured['y'], data.imag), 'The plotted data should be the real part, not the imaginary part'

# === Segment 14 ===
def test_visualize_1d_plots_real_part_not_complex_data_s14_1():
    import qutip
    import numpy as np
    import qutip.distributions as dist_mod
    x = np.linspace(-2, 2, 20)
    data = np.exp(-x ** 2) + 1j * np.sin(x)
    dist = qutip.distributions.Distribution(data=data, xvecs=[x], xlabels=['x'])
    captured = {}

    class SentinelAx:

        def plot(self, *args, **kwargs):
            captured['y'] = np.asarray(args[1])
            return []

        def set_xlabel(self, *args, **kwargs):
            pass

        def set_ylabel(self, *args, **kwargs):
            pass
    sentinel_ax = SentinelAx()
    sentinel_fig = object()
    dist._visualize_1d(fig=sentinel_fig, ax=sentinel_ax)
    assert 'y' in captured, 'ax.plot should have been called'
    assert not np.iscomplexobj(captured['y']), 'The plotted data should be real, not complex'
    np.testing.assert_allclose(captured['y'], data.real)

# === Segment 15 ===
def test_figure_import_is_not_redundantly_aliased_s15_1():
    import inspect
    import qutip.distributions as dist_mod
    source = inspect.getsource(dist_mod)
    assert 'from matplotlib.figure import Figure as Figure' not in source, 'Figure should be imported without a redundant self-alias'
    assert hasattr(dist_mod, 'Figure')

# === Segment 16 ===
def test_visualize_2d_colormap_normalization_limits_s16_1():
    import qutip
    import numpy as np
    import qutip.distributions as dist_mod
    x = np.linspace(-2, 2, 10)
    y = np.linspace(-2, 2, 10)
    data = np.exp(-(x[:, None] ** 2 + y[None, :] ** 2))
    dist = qutip.distributions.Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])
    captured = {}

    class SentinelAx:

        def contourf(self, *args, **kwargs):
            captured['norm'] = kwargs.get('norm')
            return object()

        def set_xlabel(self, *args, **kwargs):
            pass

        def set_ylabel(self, *args, **kwargs):
            pass

    class SentinelFig:

        def colorbar(self, *args, **kwargs):
            return object()
    sentinel_ax = SentinelAx()
    sentinel_fig = SentinelFig()

    class FakeColormaps:

        def __getitem__(self, key):
            return object()

    class FakeColors:

        class Normalize:

            def __init__(self, vmin, vmax):
                self.vmin = vmin
                self.vmax = vmax

    class FakeMpl:
        colormaps = FakeColormaps()
        colors = FakeColors
    orig_mpl = getattr(dist_mod, 'mpl', None)
    dist_mod.mpl = FakeMpl
    try:
        dist._visualize_2d_colormap(fig=sentinel_fig, ax=sentinel_ax)
    finally:
        if orig_mpl is not None:
            dist_mod.mpl = orig_mpl
        else:
            del dist_mod.mpl
    assert 'norm' in captured, 'contourf should have been called with a norm'
    norm = captured['norm']
    expected_lim = abs(data.real).max()
    assert norm.vmin == -expected_lim, f'Expected vmin={-expected_lim}, got {norm.vmin}'
    assert norm.vmax == expected_lim, f'Expected vmax={expected_lim}, got {norm.vmax}'

# === Segment 17 ===
def test_visualize_2d_colormap_plots_real_part_not_negated_s17_1():
    import qutip
    import numpy as np
    import qutip.distributions as dist_mod
    x = np.linspace(-2, 2, 10)
    y = np.linspace(-2, 2, 10)
    data = np.exp(-(x[:, None] ** 2 + y[None, :] ** 2)) + 0.5 * x[:, None]
    dist = qutip.distributions.Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])
    captured = {}

    class SentinelAx:

        def contourf(self, *args, **kwargs):
            captured['z'] = np.asarray(args[2])
            return object()

        def set_xlabel(self, *args, **kwargs):
            pass

        def set_ylabel(self, *args, **kwargs):
            pass

    class SentinelFig:

        def colorbar(self, *args, **kwargs):
            return object()

    class FakeColormaps:

        def __getitem__(self, key):
            return object()

    class FakeColors:

        class Normalize:

            def __init__(self, vmin, vmax):
                self.vmin = vmin
                self.vmax = vmax

    class FakeMpl:
        colormaps = FakeColormaps()
        colors = FakeColors
    orig_mpl = getattr(dist_mod, 'mpl', None)
    dist_mod.mpl = FakeMpl
    try:
        dist._visualize_2d_colormap(fig=SentinelFig(), ax=SentinelAx())
    finally:
        if orig_mpl is not None:
            dist_mod.mpl = orig_mpl
        else:
            del dist_mod.mpl
    assert 'z' in captured, 'contourf should have been called with data'
    np.testing.assert_allclose(captured['z'], data.real)
