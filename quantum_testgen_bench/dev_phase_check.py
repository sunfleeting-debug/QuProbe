from challenge_pair import *
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec
n='qutip.wigner'
m=next(x for x in MODS if x['module_import']==n)
out=ROOT/time.strftime('phase_check_%Y%m%d_%H%M%S')
out.mkdir()
print(out,flush=True)
code="""import numpy as np
from qutip.wigner import _rotation_matrix

def test_spin_half_relative_phase():
    theta, phi = 0.37, 0.73
    u = _rotation_matrix(theta, phi, 0.5)
    a, b = u[:, 0]
    # Off-diagonal of the output projector for the first basis state.
    expected = -0.5 * np.sin(theta) * (np.cos(phi) + 1j * np.sin(phi))
    np.testing.assert_allclose(a * b.conjugate(), expected, atol=1e-12, rtol=1e-10)
"""
atomic_text(out/'probe.py',code)
specs=[MutantSpec(**x) for x in read(SRC.parent/'exp2_frozen_mutants.json')[n]]
g=grade_test_suite(code,m,specs)
atomic_json(out/'score.json',json.loads(json.dumps(g,default=list)))
print(g['sandbox']['verdict'],[(x['operator'],x['lineno'],x['status']) for x in g['mutation']['details'] if x['killed']])
