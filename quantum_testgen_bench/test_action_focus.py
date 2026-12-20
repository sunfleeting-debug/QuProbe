from action_focus import action_hints
import pytest

@pytest.mark.parametrize('op,expected',[('x.dag',True),('np.conjugate',True),('x.H',True),('x.T',False),('x.inverse',False)])
def test_action(op,expected):
    site=dict(family='AIC',op=op,status='COLLAPSED')
    trace=dict(passed=1,obligations=[site])
    assert bool(action_hints(trace,''))==expected
    assert not action_hints(dict(trace,failed=1),'')
    site['status']='SATISFIED'
    assert not action_hints(trace,'')

def test_sector():
    assert not action_hints(dict(passed=1),'sector')
    assert not action_hints(dict(passed=1),'Hamiltonian')
    assert set(action_hints(dict(passed=1),'Hamiltonian in symmetry sectors'))=={'spectrum'}
