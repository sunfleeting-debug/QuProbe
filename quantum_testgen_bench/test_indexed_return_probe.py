"""Negative controls for the extra indexed metadata rule."""
from unittest.mock import patch
import pytest
from indexed_return_probe import instrument
from test_return_probe import array_probe
from return_probe import verdict

@pytest.mark.parametrize('body,expected',[
    ('assert np.isfinite(a[0]).all()', 'flag'),
    ('assert not np.isnan(a[1,0,1])', 'flag'),
    ('assert np.isfinite(a[0]).all(); assert np.allclose(a,x)', 'comparison'),
    ('assert np.isfinite(a[0]).all(); assert np.allclose(a[1],x[1])', 'unknown'),
    ('assert np.isfinite(a[0]).all(); assert a[0,0,0].real>=0', 'unknown'),
    ('assert np.isfinite(a[0]-x[0]).all()', 'unknown'),
    ('assert a.shape==x.shape', 'representation'),
])
def test_indexed_use(body,expected):
    with patch('test_return_probe.instrument',instrument):
        assert verdict(array_probe('a=value(x); '+body))==expected

def test_failed_indexed_check_still_fails():
    with patch('test_return_probe.instrument',instrument),pytest.raises(AssertionError):
        array_probe('a=value(x); assert np.isnan(a[0]).all()')
