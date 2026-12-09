"""Deterministic pytest suite for qiskit.synthesis.multi_controlled.mcx_synthesis."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import MCXGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector

from qiskit.synthesis.multi_controlled import mcx_synthesis as mcx


def reduced_matrix(circuit, num_ctrl):
    """Restrict a full unitary (with ancillas initialised to |0>) to the logical subspace."""
    dim = 2 ** (num_ctrl + 1)
    data = Operator(circuit).data
    return data[np.ix_(range(dim), range(dim))]


def expected_matrix(num_ctrl, num_qubits):
    ref = QuantumCircuit(num_qubits)
    ref.append(MCXGate(num_ctrl), range(num_ctrl + 1))
    return Operator(ref).data


def assert_logical_equivalent(circuit, num_ctrl, exact=True):
    reduced = reduced_matrix(circuit, num_ctrl)
    ref = expected_matrix(num_ctrl, circuit.num_qubits)[
        np.ix_(range(2 ** (num_ctrl + 1)), range(2 ** (num_ctrl + 1)))
    ]
    if exact:
        assert np.allclose(reduced, ref, atol=1e-9)
    else:
        diff = reduced @ ref.conj().T
        assert np.allclose(diff - np.diag(np.diag(diff)), 0, atol=1e-9)


SPECIAL = {
    0: ({'x': 1}, 1),
    1: ({'cx': 1}, 2),
    2: ({'ccx': 1}, 3),
}


@pytest.mark.parametrize("k,ops,nq", [(k, o, n) for k, (o, n) in SPECIAL.items()])
def test_special_cases(k, ops, nq):
    qc = mcx._synth_mcx_special_cases(k)
    assert qc.num_qubits == nq
    assert dict(qc.count_ops()) == ops


def test_special_cases_error():
    with pytest.raises(QiskitError):
        mcx._synth_mcx_special_cases(3)
