import pytest
from dev_dimension_checks import robust_dimensions
SRC="""def test_shape():
    with pytest.raises(ValueError) as err:
        raise ValueError(message)
    assert '(4, 4)' in str(err.value)
    assert '(5, 5)' in str(err.value)
"""
@pytest.mark.parametrize("msg",["(4,4) (5,5)","( 4, 4 ) (5,   5)","(4, 4) (5, 5)"])
def test_spaces(msg):
    code,n=robust_dimensions(SRC)
    assert n==2 and robust_dimensions(code)==(code,0)
    exec(code+"\ntest_shape()",dict(pytest=pytest,message=msg))
@pytest.mark.parametrize("msg",["(14,4) (5,5)","(4,4) (5,6)","(4,4)","(4,4,0) (5,5)"])
def test_wrong(msg):
    with pytest.raises(AssertionError):
        exec(robust_dimensions(SRC)[0]+"\ntest_shape()",dict(pytest=pytest,message=msg))
def test_unrelated():
    other=SRC.replace("str(err.value)","str(other)")
    assert robust_dimensions(other)==(other,0)
