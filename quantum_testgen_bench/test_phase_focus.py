from phase_focus import phase_hint
import pytest

@pytest.mark.parametrize('expr,ok', [('exp(0j*t)',False),('global_phase_operation(exp(1j*t))',False),('la.expm(1j * t * H)',True),('exp(-0.5j*t)',True),('(1+0j)*x',False),('np.exp(t)',False),('foo(1j*x)',False)])
def test_hint(expr,ok):
    site=dict(family='PCV',status='SATISFIED',snippet=expr)
    trace=dict(passed=1,obligations=[site])
    assert bool(phase_hint(trace)) == ok
    assert not phase_hint(dict(trace,failed=1))
    for change in [dict(status='COLLAPSED'),dict(family='AIC')]:
        assert not phase_hint(dict(trace,obligations=[dict(site,**change)]))
