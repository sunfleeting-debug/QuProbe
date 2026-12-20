from batch_oracle import instrument,hint
import pytest

def run(body):
    ns={'__name__':'example'}
    source="""import numpy as np
def grad(x):
    return x.copy()
"""
    code=source+"""
class Api:
    grad=staticmethod(grad)
x=np.ones((2,2,2))
g=Api.grad(x)
"""+body
    exec(instrument(code,source,'example'),ns)
    return ns['_qp_rows']

@pytest.mark.parametrize('body',[
    'assert g.shape==x.shape; assert np.isfinite(g).all()',
    'np.testing.assert_allclose(x,x)',
    'np.testing.assert_allclose(g,g)',
    'np.allclose(g,x)',
    'np.testing.assert_allclose(g[0],x[0])',
])
def test_missing(body):
    assert hint(run(body))

@pytest.mark.parametrize('body',[
    'np.testing.assert_allclose(g,x)',
    'assert np.allclose(g,x)',
    'for i in range(2): np.testing.assert_array_equal(g[i],x[i])',
])
def test_compared(body):
    rows=run(body)
    assert rows[0]['compared']==[0,1] and not hint(rows)

def test_preserve_failure():
    with pytest.raises(AssertionError):
        run('np.testing.assert_allclose(g,x+1)')

def test_contract_requires_observed_vector_and_missing_check():
    src="def vjp(x,y,grad_out): return x.copy()"
    for weight,expected in [("np.ones(3)",True),("np.ones((3,2,2))",False),("np.ones(2)",False)]:
        ns={"__name__":"example"}
        code="import numpy as np\n"+src+"\nclass Api: vjp=staticmethod(vjp)\nx=np.ones((3,2,2))\ng=Api.vjp(x,x,"+weight+")"
        exec(instrument(code,src,"example"),ns)
        rows=ns["_qp_rows"]
        assert "vector weights" not in hint(rows)
        assert ("vector weights" in hint(rows,contract=True))==expected
        rows[0]["compared"]=[0,1,2]
        assert not hint(rows,contract=True)
