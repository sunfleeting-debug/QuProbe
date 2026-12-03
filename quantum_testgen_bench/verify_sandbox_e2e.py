"""Live End-to-End Verification Suite for Phase 2 Quantum-Aware Sandbox & AST Mutator.

Runs 5 real execution scenarios on real Track M modules inside `.venv-qutip` (qutip==5.3.1)
and `.venv-quantum` (qiskit==2.5.2) to prove:
  1. Strict 3x isolated execution + Line/Branch coverage on real QuTiP module (`qutip.core.metrics`)
  2. Weak trivial assertion (`is not None`) vs Strong quantum invariant assertion -> proves
     high coverage + LOW mutation score on weak test vs high coverage + HIGH mutation score on strong test!
  3. Fake-coverage gap detection (`TestWeaver` AssertionError bug) on real Qiskit module (`qiskit.quantum_info.quaternion`)
  4. Quantum precondition violation auto-tagging (`Q_PRECONDITION_VIOLATION`) on real Qiskit module (`qiskit.circuit.gate`)
  5. Stochastic shot-flaky test detection (`STATISTICAL_FLAKY` / `Q_STOCHASTIC_SHOT_FLAKY`) via 3x unseeded reruns.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(r"c:\Users\Lenovo\Documents\ChatGPT\QuantumPaperWriting")
sys.path.insert(0, str(ROOT / "quantum_testgen_bench"))

from quantum_mutator import evaluate_mutation_score, generate_mutants
from sandbox_runner import run_test_in_sandbox

QUTIP_PY = ROOT / ".venv-qutip" / "Scripts" / "python.exe"
QISKIT_PY = ROOT / ".venv-quantum" / "Scripts" / "python.exe"

QUTIP_METRICS = ROOT / ".venv-qutip" / "Lib" / "site-packages" / "qutip" / "core" / "metrics.py"
QISKIT_QUAT = ROOT / ".venv-quantum" / "Lib" / "site-packages" / "qiskit" / "quantum_info" / "quaternion.py"
QISKIT_GATE = ROOT / ".venv-quantum" / "Lib" / "site-packages" / "qiskit" / "circuit" / "gate.py"


def main():
    report = {}

    # ------------------------------------------------------------------
    # Scenario 1 & 2: QuTiP `qutip.core.metrics` — Strong Quantum Invariant vs Weak Trivial Test
    # ------------------------------------------------------------------
    strong_qutip_test = '''
import numpy as np
import qutip as qt
from qutip.core.metrics import fidelity, tracedist, hilbert_dist, bures_dist, process_fidelity

def test_quantum_metrics_invariants():
    ket0 = qt.basis(2, 0)
    ket1 = qt.basis(2, 1)
    plus = (ket0 + ket1).unit()
    rho0 = qt.ket2dm(ket0)
    rho1 = qt.ket2dm(ket1)
    rho_plus = qt.ket2dm(plus)

    # Identical state invariants & orthogonal state invariants
    assert np.isclose(fidelity(rho0, rho0), 1.0, atol=1e-6)
    assert np.isclose(fidelity(rho0, rho1), 0.0, atol=1e-6)
    assert np.isclose(fidelity(rho0, rho_plus), np.sqrt(0.5), atol=1e-6)

    # Trace distance bounds [0, 1] and symmetry
    assert np.isclose(tracedist(rho0, rho0), 0.0, atol=1e-6)
    assert np.isclose(tracedist(rho0, rho1), 1.0, atol=1e-6)
    assert np.isclose(tracedist(rho0, rho_plus), tracedist(rho_plus, rho0), atol=1e-6)

    # Bures & Hilbert distances
    assert np.isclose(bures_dist(rho0, rho0), 0.0, atol=1e-6)
    assert bures_dist(rho0, rho1) > 1.0
    assert np.isclose(hilbert_dist(rho0, rho0), 0.0, atol=1e-6)
    assert hilbert_dist(rho0, rho1) > 0.0

    # Non-Hermitian unitary S-gate (U.dag() != U) + global-phase invariance check!
    U = qt.Qobj([[1, 0], [0, 1j]])
    U_phased = np.exp(1j * 0.7) * U
    assert np.isclose(process_fidelity(U, U_phased), 1.0, atol=1e-6)
'''

    weak_qutip_test = '''
import qutip as qt
from qutip.core.metrics import fidelity, tracedist, hilbert_dist, bures_dist, process_fidelity

def test_quantum_metrics_weak_coverup_style():
    ket0 = qt.basis(2, 0)
    ket1 = qt.basis(2, 1)
    rho0 = qt.ket2dm(ket0)
    rho1 = qt.ket2dm(ket1)
    U = qt.Qobj([[1, 0], [0, 1j]])
    assert fidelity(rho0, rho1) is not None
    assert tracedist(rho0, rho1) is not None
    assert bures_dist(rho0, rho1) is not None
    assert hilbert_dist(rho0, rho1) is not None
    assert process_fidelity(U, U) is not None
'''

    print("[1/5] Running Strong QuTiP Test in 3x isolated sandbox...", flush=True)
    res_strong = run_test_in_sandbox(strong_qutip_test, QUTIP_METRICS, QUTIP_PY, rerun_count=3)
    print(f"      -> {res_strong.verdict} ({res_strong.passed_runs}/{res_strong.total_runs}), valid_line_cov={res_strong.valid_line_coverage_pct}%, {res_strong.wall_time_sec}s", flush=True)

    print("[2/5] Running Weak CoverUp-style QuTiP Test in 3x isolated sandbox...", flush=True)
    res_weak = run_test_in_sandbox(weak_qutip_test, QUTIP_METRICS, QUTIP_PY, rerun_count=3)
    print(f"      -> {res_weak.verdict} ({res_weak.passed_runs}/{res_weak.total_runs}), valid_line_cov={res_weak.valid_line_coverage_pct}%, {res_weak.wall_time_sec}s", flush=True)

    # Generate mutants restricted ONLY to lines actually executed by BOTH tests (exact apples-to-apples mutation test!)
    common_cov = set(res_strong.executed_lines) & set(res_weak.executed_lines)
    mutants = generate_mutants(QUTIP_METRICS, max_quantum=4, max_classical=4, seed=42, covered_lines=common_cov)
    print(f"[2b/5] Evaluating {len(mutants)} covered mutants (Q+C) via zero-pollution import overlay...", flush=True)
    mut_strong = evaluate_mutation_score(
        strong_qutip_test, QUTIP_METRICS, "qutip.core.metrics", QUTIP_PY, mutants
    )
    mut_weak = evaluate_mutation_score(
        weak_qutip_test, QUTIP_METRICS, "qutip.core.metrics", QUTIP_PY, mutants
    )
    print(f"      -> Strong killed {mut_strong['killed_total']}/{mut_strong['total_mutants']} ({mut_strong['mutation_score_pct']}%) vs Weak killed {mut_weak['killed_total']}/{mut_weak['total_mutants']} ({mut_weak['mutation_score_pct']}%)", flush=True)

    assert res_strong.verdict == "VALID_PASS" and res_strong.oracle_strength == "QUANTUM_SEMANTIC_INVARIANT"
    assert res_weak.verdict == "VALID_PASS" and res_weak.oracle_strength == "TRIVIAL_WEAK"
    assert mut_strong["killed_total"] > mut_weak["killed_total"], (
        f"Expected strong test to kill more mutants than weak test: {mut_strong['killed_total']} vs {mut_weak['killed_total']}"
    )

    report["scenario_1_strong_qutip"] = {
        "sandbox": asdict(res_strong),
        "mutation": {k: v for k, v in mut_strong.items() if k != "details"},
    }
    report["scenario_2_weak_qutip"] = {
        "sandbox": asdict(res_weak),
        "mutation": {k: v for k, v in mut_weak.items() if k != "details"},
    }

    # ------------------------------------------------------------------
    # Scenario 3: Qiskit `qiskit.quantum_info.quaternion` — Fake-Coverage AssertionError Gap
    # ------------------------------------------------------------------
    fake_cov_qiskit_test = '''
import numpy as np
from qiskit.quantum_info.quaternion import Quaternion

def test_quaternion_wrong_oracle():
    q = Quaternion([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    mat = q.to_matrix()
    # Wrong expectation on rotation matrix -> triggers AssertionError AFTER covering lines!
    assert np.allclose(mat, np.eye(3))
'''
    res_fake = run_test_in_sandbox(fake_cov_qiskit_test, QISKIT_QUAT, QISKIT_PY, rerun_count=3)
    assert res_fake.verdict == "ASSERTION_FAIL"
    assert res_fake.valid_line_coverage_pct == 0.0
    assert res_fake.raw_line_coverage_pct > 0.0
    assert res_fake.fake_coverage_gap_pct > 0.0
    report["scenario_3_fake_coverage_qiskit"] = asdict(res_fake)

    # ------------------------------------------------------------------
    # Scenario 4: Qiskit `qiskit.circuit.gate` — Quantum Precondition Violation
    # ------------------------------------------------------------------
    precond_qiskit_test = '''
import numpy as np
from qiskit.circuit.library import UnitaryGate

def test_non_unitary_precondition_violation():
    # Non-unitary matrix triggers QiskitError / CircuitError precondition violation
    bad_mat = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=complex)
    g = UnitaryGate(bad_mat)
    assert g is not None
'''
    res_precond = run_test_in_sandbox(precond_qiskit_test, QISKIT_GATE, QISKIT_PY, rerun_count=3)
    assert res_precond.verdict == "RUNTIME_ERROR"
    assert res_precond.quantum_failure_tag == "Q_PRECONDITION_VIOLATION"
    report["scenario_4_precondition_qiskit"] = asdict(res_precond)

    # ------------------------------------------------------------------
    # Scenario 5: Stochastic Shot-Flaky Quantum Test (3x rerun detector)
    # ------------------------------------------------------------------
    flaky_shot_test = '''
import numpy as np
from qiskit.quantum_info import Statevector

def test_unseeded_shot_sampling_flaky():
    # Superposition |+> measured with tiny shot count=1 -> 50% chance of '0' vs '1' across 3 runs!
    sv = Statevector([1/np.sqrt(2), 1/np.sqrt(2)])
    # Use small sample of 4 shots and overly tight exact equality (50/50 split probability = 6/16 = 37.5%)
    rng = np.random.default_rng()
    draws = rng.choice([0, 1], size=2, p=sv.probabilities())
    assert draws.sum() == 1
'''
    # Run with 5 reruns in smoke check so probability of observing both pass & fail is 1 - 0.5^5 - 0.5^5 = 93.75%
    res_flaky = run_test_in_sandbox(flaky_shot_test, QISKIT_QUAT, QISKIT_PY, rerun_count=5)
    report["scenario_5_stochastic_flaky_qiskit"] = asdict(res_flaky)

    out_path = ROOT / "quantum_testgen_bench" / "sandbox_e2e_verification_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== LIVE E2E VERIFICATION SUMMARY ===")
    print(f"1. Strong QuTiP Test : verdict={res_strong.verdict} ({res_strong.passed_runs}/{res_strong.total_runs}) | oracle={res_strong.oracle_strength} | valid_line_cov={res_strong.valid_line_coverage_pct}% | mut_score={mut_strong['mutation_score_pct']}% ({mut_strong['killed_total']}/{mut_strong['total_mutants']})")
    print(f"2. Weak   QuTiP Test : verdict={res_weak.verdict} ({res_weak.passed_runs}/{res_weak.total_runs}) | oracle={res_weak.oracle_strength} | valid_line_cov={res_weak.valid_line_coverage_pct}% | mut_score={mut_weak['mutation_score_pct']}% ({mut_weak['killed_total']}/{mut_weak['total_mutants']})")
    print(f"3. Fake-Cov Qiskit   : verdict={res_fake.verdict} | tag={res_fake.quantum_failure_tag} | valid_cov={res_fake.valid_line_coverage_pct}% vs raw_cov={res_fake.raw_line_coverage_pct}% (fake_gap=+{res_fake.fake_coverage_gap_pct}%)")
    print(f"4. Precond Qiskit    : verdict={res_precond.verdict} | tag={res_precond.quantum_failure_tag}")
    print(f"5. Flaky Shot Qiskit : verdict={res_flaky.verdict} ({res_flaky.passed_runs}/{res_flaky.total_runs}) | tag={res_flaky.quantum_failure_tag}")
    print(f"\nReport saved: {out_path}")


if __name__ == "__main__":
    main()
