"""Unified Phase 2/5 Offline Evaluation CLI for Quantum Test Case Generation.

Evaluates any candidate pytest file against a target module from Track M (Quantum) or Track C (Classical)
strictly enforcing `quantum_testgen_selection/experiment_protocol.json` (3x rerun, 30s timeout, strict vs raw
coverage gap, quantum assertion strength, quantum failure taxonomy, and optional Classical+Quantum mutation score).

Usage:
    python quantum_testgen_bench/evaluate_suite.py \
        --test-file path/to/test_gen.py \
        --target-file path/to/target.py \
        --module-import qutip.core.metrics \
        --target-python .venv-qutip/Scripts/python.exe \
        --with-mutation \
        --out-json result.json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(r"c:\Users\Lenovo\Documents\ChatGPT\QuantumPaperWriting")
sys.path.insert(0, str(ROOT / "quantum_testgen_bench"))

from quantum_mutator import evaluate_mutation_score, generate_mutants
from sandbox_runner import run_test_in_sandbox


def main():
    ap = argparse.ArgumentParser(description="Evaluate a generated pytest file in the quantum-aware isolated sandbox.")
    ap.add_argument("--test-file", required=True, help="Path to generated pytest file")
    ap.add_argument("--target-file", required=True, help="Path to target Python module file")
    ap.add_argument("--module-import", required=True, help="Importable dotted module path (e.g. qutip.core.metrics)")
    ap.add_argument("--target-python", required=True, help="Python executable for the target environment")
    ap.add_argument("--extra-sys-path", action="append", default=[], help="Extra sys.path entries")
    ap.add_argument("--with-mutation", action="store_true", help="Run covered-line Classical+Quantum mutation testing")
    ap.add_argument("--max-q-mutants", type=int, default=10)
    ap.add_argument("--max-c-mutants", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="", help="Optional output JSON path")
    args = ap.parse_args()

    test_code = Path(args.test_file).read_text(encoding="utf-8")
    sbx = run_test_in_sandbox(
        test_code=test_code,
        target_module_path=args.target_file,
        target_python=args.target_python,
        extra_sys_path=args.extra_sys_path,
    )

    payload = {
        "test_file": str(Path(args.test_file).resolve()),
        "target_file": str(Path(args.target_file).resolve()),
        "module_import": args.module_import,
        "sandbox": asdict(sbx),
        "mutation": None,
    }

    if args.with_mutation and sbx.verdict == "VALID_PASS" and sbx.executed_lines:
        mutants = generate_mutants(
            target_module_path=args.target_file,
            max_quantum=args.max_q_mutants,
            max_classical=args.max_c_mutants,
            seed=args.seed,
            covered_lines=set(sbx.executed_lines),
        )
        payload["mutation"] = evaluate_mutation_score(
            test_code=test_code,
            target_module_path=args.target_file,
            module_import=args.module_import,
            target_python=args.target_python,
            mutants=mutants,
            extra_sys_path=args.extra_sys_path,
        )

    out_str = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(out_str, encoding="utf-8")
    print(out_str)


if __name__ == "__main__":
    main()
