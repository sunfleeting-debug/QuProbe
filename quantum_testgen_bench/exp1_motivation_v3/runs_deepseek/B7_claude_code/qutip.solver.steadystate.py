@pytest.fixture
def liouv_two():
    return liouvillian(qzero(2), [sigmam()])

def test_pseudo_inverse_default(liouv_two):
    R = pseudo_inverse(liouv_two)
    assert isinstance(R, Qobj)
    assert R.dims == liouv_two.dims

def test_pseudo_inverse_rhoss(liouv_two):
    rhoss = steadystate(liouv_two)
    R = pseudo_inverse(liouv_two, rhoss)
    ...

def test_pseudo_inverse_methods(liouv_two):
    for method in ["pinv", "solve", "lstsq", "splu", "scipy", "numpy"]:
        R = pseudo_inverse(liouv_two.copy(), method=method)