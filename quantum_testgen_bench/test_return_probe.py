from return_probe import instrument, verdict, evidence
import pytest
import sys
import types

def rows_for(body,src='def value(): return 1.5'):
    module=types.ModuleType('sample')
    exec(src,module.__dict__)
    code='from sample import value as get\nimport pytest, numpy as np\ndef test_it():\n    '+body
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules,'sample',module)
        env={}
        exec(instrument(code,src,'sample'),env)
        env['test_it']()
        return env['_qo_rows']

def probe(body):
    return [row['status'] for row in rows_for(body)]

@pytest.mark.parametrize('body',[
    'assert get()==pytest.approx(1.5)',
    'x=get(); y=x; assert np.isclose(y,1.5)',
    'x=get(); np.testing.assert_allclose(x,1.5)',
    'x=get(); assert 1.5==x',
])
def test_direct(body):
    assert probe(body)==['direct']

@pytest.mark.parametrize('body',[
    'x=get(); assert np.allclose(1,1)',
    'x=get(); assert x==x',
    'x=get(); assert x==pytest.approx(x)',
    'x=get(); y=x; assert np.isclose(x,y)',
    'x=get(); assert np.isfinite(x)',
    'x=get(); x=1.5; assert x==1.5',
    'x=get(); np.isclose(x,1.5)',
    'x=get(); assert abs(x-1.5)<1e-6',
])
def test_conservative(body):
    assert 'direct' not in probe(body)

def test_same_test_distinct_calls():
    assert probe('x=get(); y=get(); assert x==1.5')==['direct','unobserved']

def test_no_hidden_failure():
    with pytest.raises(AssertionError):
        probe('assert get()==0')

def test_module_alias_and_nested_result():
    source="def value(): return 1.5"
    code="from sample import sub as api\nimport numpy as np\ndef test_it():\n    assert np.isfinite(api.value())\n    assert api.value()==1.5"
    pkg=types.ModuleType("sample")
    pkg.sub=types.ModuleType("sample.sub")
    exec(source,pkg.sub.__dict__)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules,'sample',pkg)
        env={}
        exec(instrument(code,source,'sample.sub'),env)
        env['test_it']()
        assert [r['status'] for r in env['_qo_rows']]==['indirect','direct']

@pytest.mark.parametrize('branch',['True','False'])
def test_branch_assignment(branch):
    assert probe(f'if {branch}:\n        x=get()\n    else:\n        x=get()\n    assert x==1.5')==['direct']

def array_probe(body):
    src="def value(x): return x.copy()"
    module=types.ModuleType('sample')
    exec(src,module.__dict__)
    code="from sample import value\nimport numpy as np\ndef test_it():\n    x=np.ones((2,3,3),dtype=complex)\n    "+body
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules,'sample',module)
        env={}
        exec(instrument(code,src,'sample'),env)
        env['test_it']()
        return env['_qo_rows']

def test_input_contexts():
    rows=array_probe("a=value(x); b=value(x[0]*1j); c=value(x[0,0]); d=value(np.array([np.nan]))")
    assert [r['inputs'] for r in rows]==[['3D-real'],['2D-imag'],['1D-real'],['unknown']]

def test_metadata_only():
    r,=array_probe('a=value(x); assert a.shape==x.shape; assert np.isfinite(a).all()')
    assert r['uses']==['metadata'] and not r['indices']

@pytest.mark.parametrize('body,indices',[
    ('for i in range(2): np.testing.assert_allclose(a[i],x[i])',[0,1]),
    ('np.testing.assert_allclose(a[-1],x[-1])',[1]),
    ('np.testing.assert_allclose(a[0],a[0])',[]),
    ('assert np.allclose(x[0],x[1])',[]),
])
def test_index_comparison(body,indices):
    r,=array_probe('a=value(x)\n    '+body)
    assert r['indices']==indices

@pytest.mark.parametrize("body",[
    "assert a is not None",
    "assert np.isfinite(np.asarray(a)).all()",
    "assert np.allclose(a,a)",
])
def test_no_numerical_evidence(body):
    r,=array_probe("a=value(x); "+body)
    assert r["uses"]==["metadata"]

def test_numpy_almost_equal():
    r,=array_probe("a=value(x); np.testing.assert_array_almost_equal(a,x)")
    assert r["status"]=="direct"

def test_mixed_metadata_and_value():
    r,=array_probe("a=value(x); assert a is not None; assert np.allclose(a,x)")
    assert r["status"]=="direct"

@pytest.mark.parametrize('body,expected',[
    ('x=get(); assert abs(x-1.5)<1e-5','derived'),
    ('assert isinstance(get(),float)','type_contract'),
    ('x=get(); assert type(x)==float','type_contract'),
    ('x=get(); y=x; np.testing.assert_array_equal(x,y)','metadata'),
    ('x=get(); np.testing.assert_allclose(actual=x,desired=1.5)','direct'),
    ('x=get(); assert np.all(np.isclose(x,1.5))','direct'),
    ('x=get(); a=x*2; b=a+1; assert b==4','derived'),
    ('a=get()*2; assert a==3','derived'),
    ('x=get(); a=x*2; a=3; assert a==3','indirect'),
    ('x=get(); y=x*2; assert y==x*2','indirect'),
    ('x=get(); assert np.allclose(np.asarray(x),np.asarray(x))','indirect'),
    ('x=get(); y=x; assert abs(x-y)<1e-6','indirect'),
    ('x=get(); assert x-x==0','indirect'),
    ('x=get(); y=x*2; np.isclose(y,3)','indirect'),
    ('x=get(); y=x; assert np.isfinite(y)','metadata'),
    ('x=get(); assert isinstance(x,float); assert x==1.5','direct'),
])
def test_use_categories(body,expected):
    row,=rows_for(body)
    assert evidence(row)==expected

def test_difference_and_reduction():
    records=array_probe("fd=(value(x)-value(x*0.5))/0.5; grad=value(x); actual=np.real(np.sum(grad*x,axis=(1,2))); np.testing.assert_allclose(actual,np.real(np.sum(fd,axis=(1,2))))")
    assert [evidence(r) for r in records]==['derived']*3

@pytest.mark.parametrize('block,expected',[
    ('assert a==b','all_indices'),
    ('assert a==b; break','partial'),
    ('assert a==a','indirect'),
    ('assert np.isfinite(a)','indirect'),
    ('a=42; assert a==42','indirect'),
])
def test_list_iteration(block,expected):
    row,=rows_for('xs=get()\n    for a,b in zip(xs,[1,2]): '+block,'def value(): return [1,2]')
    assert evidence(row)==expected

def test_mixed_group_stays_unknown():
    assert verdict(rows_for("x=get(); assert isinstance(x,float); assert np.isfinite(get())"))=='unknown'
    assert verdict(rows_for("x=get(); assert isinstance(x,float); y=get(); assert np.isfinite(y)"))=='unknown'
    assert verdict(rows_for("x=get(); assert isinstance(x,float)"))=='type_contract'
    assert verdict([])=='unknown'

def test_derived_failure_propagates():
    with pytest.raises(AssertionError):
        rows_for("x=get(); y=x*2; np.testing.assert_allclose(y,4)")
    with pytest.raises(AssertionError):
        rows_for("xs=get()\n    for a,b in zip(xs,[1,3]): assert a==b","def value(): return [1,2]")

@pytest.mark.parametrize('body,result',[
    ('a=value(x); assert a.shape==x.shape','representation'),
    ('a=value(x); assert np.issubdtype(a.dtype,np.complexfloating)','representation'),
    ('a=value(x); np.allclose(a,x)','flag'),
    ('a=value(x); assert a.shape==x.shape; assert np.isfinite(a).all()','flag'),
    ('a=value(x); assert np.allclose(a,a)','flag'),
    ('a=value(x); assert np.allclose(np.trace(a),np.trace(x))','comparison'),
    ('a=value(x); np.allclose(a,x); assert np.allclose(a,x)','comparison'),
])
def test_feedback_filters(body,result):
    from return_feedback import build_feedback
    rows=array_probe(body)
    assert verdict(rows)==result
    assert bool(build_feedback(rows))==(result=='flag')

def test_feedback_separates_contexts():
    from return_feedback import build_feedback
    rows=array_probe('a=value(x); assert np.isfinite(a).all(); b=value(x[0]); assert np.allclose(b,x[0])')
    assert '3D-real' in build_feedback(rows)
    assert '2D-real' not in build_feedback(rows)
    assert not build_feedback(rows+array_probe('a=value(x); assert np.allclose(a,x)'))
