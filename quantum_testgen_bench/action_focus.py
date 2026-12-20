"""Additional oracle guidance, layered over the existing phase hint."""
import re

def action_hints(trace, source):
    if trace.get('error') or trace.get('failed') or not trace.get('passed'):
        return {}
    hints = {}
    if any(x.get('family') == 'AIC' and x.get('status') == 'COLLAPSED'
           and x.get('op','').split('.')[-1] in {'dag','adjoint','conj','conjugate','H'}
           for x in trace.get('obligations', [])):
        hints['adjoint'] = (
            'For an exercised conjugation or adjoint, use valid complex inputs with '
            'nonzero relative phase and unequal amplitudes. Where permitted choose a '
            'non-Hermitian operator. Predict a specific probability, overlap or signed '
            'expectation from a small independent calculation. Check the actual value, '
            'not just normalization. Preserve all input and equivalence contracts.')
    if re.search(r'\b(?:[a-z_]*sector[s]?|eigenspace[s]?)\b',source,re.I) and re.search(
            r'\b(?:hamiltonian|eigenvalues?|spectrum)\b',source,re.I):
        hints['spectrum'] = (
            'If the API reduces a Hermitian operator to a symmetry sector, compare '
            'its sorted eigenvalues including multiplicities to independently derived '
            'energies for two valid sectors of a small commuting example. Respect '
            'constant offsets and basis conventions. Do not compare eigenvector coordinates '
            'or rely solely on the spectrum when operator action is specified.')
    return hints
