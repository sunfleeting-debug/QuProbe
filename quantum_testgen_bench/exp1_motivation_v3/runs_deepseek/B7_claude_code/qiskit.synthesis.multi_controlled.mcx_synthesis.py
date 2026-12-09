# Test suite for qiskit.synthesis.multi_controlled.mcx_synthesis
"""Deterministic unit tests for the installed
qiskit.synthesis.multi_controlled.mcx_synthesis module.
"""

import warnings

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit.library import MCXGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator
from qiskit.synthesis.multi_controlled import mcx_synthesis as mcx

warnings.filterwarnings("ignore", category=DeprecationWarning)


def _mcx_matrix(num_ctrl):
    return np.asarray(Operator(MCXGate(num_ctrl)).data)


def _check_action_ancilla_zero(circ, num_ctrl):
    n = circ.num_qubits
    op = np.asarray(Operator(circ).data)
    for i in range(2 ** (num_ctrl + 1)):
        out = op[:, i]
        expected = np.zeros(2 ** n, dtype=complex)
        bits = [(i >> b) & 1 for b in range(num_ctrl + 1)]
        if all(bits[b] for b in range(num_ctrl)):
            bits[num_ctrl] ^= 1
        j = sum(bits[b] << b for b in range(num_ctrl + 1))
        expected[j] = 1.0
        assert np.allclose(out, expected), "mismatch for input %d" % i


def _check_full_unitary(circ, num_ctrl):
    n = circ.num_qubits
    nanc = n - (num_ctrl + 1)
    op = np.asarray(Operator(circ).data)
    expected = np.kron(np.eye(2 ** nanc, dtype=complex), _mcx_matrix(num_ctrl))
    assert np.allclose(op, expected)
