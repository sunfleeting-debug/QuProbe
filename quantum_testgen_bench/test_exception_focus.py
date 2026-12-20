from exception_focus import exception_hint

SRC = """def public(a,b):
    if a.imag:
        raise ValueError('a')
    if b.imag:
        raise ValueError('b')
def _internal():
    if True:
        raise AssertionError()
"""

def test_only_missed_raises():
    hint=exception_hint(SRC,{2,3,4,7})
    assert 'b.imag -> ValueError' in hint
    assert 'a.imag' not in hint and 'internal' not in hint

def test_no_executed_guard():
    assert not exception_hint(SRC,set())
    assert not exception_hint(SRC,{2,3,4,5})

def test_cap():
    assert 'b.imag' not in exception_hint(SRC,{2,4},limit=1)

def test_computed_diagnostic():
    from exception_focus import diagnostic_hint
    source="""def shape(x):
    if x.ndim:
        raise ValueError(f"expected {(d*d,d*d)}, got {x.shape}")
    if not x:
        raise ValueError(f"got {x}")
"""
    assert not diagnostic_hint(source,{2,4,5})
    note=diagnostic_hint(source,{3,5})
    assert "shape L3" in note and "L5" not in note and "d*d" not in note
    assert not diagnostic_hint(source,{3},limit=0)
    assert not diagnostic_hint(source.replace("def shape","def _shape"),{3})
