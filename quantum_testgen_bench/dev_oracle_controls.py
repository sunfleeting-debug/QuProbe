from phase_pair import *
from exp2_grading import grade_test_suite
from quantum_mutator import MutantSpec
out=ROOT/time.strftime('oracle_controls_%Y%m%d_%H%M%S')
out.mkdir()
print(out,flush=True)
tests={'qutip.wigner':'''import numpy as np
from qutip import Qobj
from qutip.wigner import spin_q_function

def test_signed_spin_contrast():
    theta = np.array([0.37,1.13])
    phi = np.array([0.29,1.71])
    # Coherent spin-1/2 projected on the +Y eigenstate.
    rho = Qobj([[0.5,-0.5j],[0.5j,0.5]])
    q,_,_ = spin_q_function(rho,theta,phi)
    expected = (1 + np.outer(np.sin(phi),np.sin(theta)))/2
    np.testing.assert_allclose(q,expected,atol=1e-10)
''','pennylane.qchem.tapering':'''import numpy as np
import pennylane as qp
from pennylane.qchem.tapering import taper, paulix_ops
from pennylane.pauli import pauli_sentence

def test_sector_energy():
    generators = [qp.Z(0)]
    xops = paulix_ops(generators, num_qubits=2)
    h = 2.0*qp.Z(0) + 0.75*qp.Z(1)
    for sector in (-1,1):
        reduced = taper(h,generators,xops,[sector])
        energies = np.linalg.eigvalsh(qp.matrix(reduced))
        np.testing.assert_allclose(energies,2*sector + np.array([-0.75,0.75]),atol=1e-10)
'''}
for n,code in tests.items():
 m=next(x for x in MODS if x['module_import']==n)
 atomic_text(out/(n+'.py'),code)
 specs=[MutantSpec(**x) for x in read(SRC.parent/'exp2_frozen_mutants.json')[n]]
 g=grade_test_suite(code,m,specs)
 atomic_json(out/(n+'.json'),json.loads(json.dumps(g,default=list)))
 print(n,g['sandbox']['verdict'],[(x['operator'],x['lineno']) for x in g['mutation']['details'] if x['killed']],flush=True)
