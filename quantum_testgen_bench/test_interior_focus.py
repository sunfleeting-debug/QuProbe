from interior_focus import interior_hint

SRC="""def metric(x):
    y=x.conj()
    return max(0.0,y.real)
"""
def test_covered_pair():
    assert "metric" in interior_hint(SRC,{2,3})
    assert not interior_hint(SRC,{2})
    assert not interior_hint(SRC,{3})
    assert not interior_hint(SRC.replace("0.0","1.0"),{2,3})
    assert not interior_hint(SRC.replace("metric","_metric"),{2,3})

def test_separate_functions():
    assert not interior_hint("def f(x): return x.conj()\ndef g(x): return max(0,x)",{1,2})
