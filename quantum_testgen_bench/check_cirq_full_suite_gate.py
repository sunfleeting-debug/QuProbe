"""Offline development check to run inside the Cirq image."""
import sys
from full_suite_gate import refine, _passes
from equiv_fp_eval import evaluate_equiv_fp

MODULE = "cirq.testing.random_circuit"
SUITE = """
import cirq
import numpy as np
from cirq.testing.random_circuit import random_circuit

def test_standalone_circuit():
    qubit = cirq.LineQubit(0)
    circuit = random_circuit([qubit], 1, 1.0, {cirq.X: 1}, random_state=42)
    assert np.allclose(cirq.unitary(circuit), [[0, 1], [1, 0]], atol=1e-9)
"""

if __name__ == "__main__":
    revised, audit = refine(SUITE, MODULE, sys.executable, ["test_standalone_circuit"])
    assert audit["status"] == "repaired", audit
    for suite, expected in [(SUITE, 1), (revised, 0)]:
        score = evaluate_equiv_fp(suite, MODULE, sys.executable,
                                  transforms=["EQ_CIRCUIT_GLOBAL_PHASE"])
        assert not score["incomplete"], score
        assert score["total_triggered_checks"] == 1, score
        assert score["total_false_positives"] == expected, score
    assert not _passes(revised.replace("{cirq.X: 1}", "{cirq.Y: 1}"), sys.executable)
    print("Cirq global-phase false positives: 1/1 -> 0/1. Wrong gate detected.")
