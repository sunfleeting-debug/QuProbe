# QuProbe

**QuProbe: Runtime Algebraic Feedback and Degeneracy-Guided Automated Unit Test Generation for Quantum Software Libraries**

QuProbe is an execution-guided unit test generation and evaluation framework targeting real-world quantum software libraries (e.g., **Qiskit** and **QuTiP**). Rather than stopping once candidate tests pass and achieve high line coverage, QuProbe instruments the target library inside its native package namespace to observe coordinate-free algebraic/spectral summaries, detects symmetry/subspace input degeneracy and shallow oracles, and drives targeted test refinement under strict runtime and determinism budgets.

---

## Key Components

| Module | Implementation | Role |
| :--- | :--- | :--- |
| **Module A** (`QuantumAlgebraicProbe`) | `quantum_testgen_bench/run_L4_qtestweaver.py` | Zero-overhead in-package instrumentation extracting coordinate-free algebraic & spectral summaries (`dims`, `imag_ratio`, Hermiticity/symmetry/unitarity errors, trace, purity, `min_eig`) and runtime precondition exception contracts. |
| **Module B** (`SelectiveHarvestRepair`) | `quantum_testgen_bench/fair_harness.py`, `run_L4_qtestweaver.py` | AST per-function / per-method selective harvesting and preamble-preserving targeted repair for failing tests, paired with collision-safe `__future__`-hoisting test merging. |
| **Module C** (`SymmetryDegeneracyAuditor`) | `quantum_testgen_bench/run_L4_qtestweaver.py` | Dynamic runtime degeneracy detector identifying real-subspace (D1), adjoint/symmetric (D2), and diagonal/trivial (D3) input collapse together with AST shallow-vs-quantitative oracle coupling analysis (D4). |
| **Module D** (`HilbertBudgetGuard`) | `quantum_testgen_bench/run_L4_qtestweaver.py`, `sandbox_runner.py` | Compact Hilbert-space & per-snippet runtime gating (`<=14s`) plus isolated `3×` rerun determinism verification. |

---

## Repository Structure

```text
QuProbe/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
└── quantum_testgen_bench/
    ├── fair_harness.py                   # Leveled shared harness, high-level principles, AST merger, frozen mutant evaluator
    ├── run_L4_qtestweaver.py             # QuProbe generator with full switchable ablations (full/no_A/naive_repr/no_B/no_C/no_D)
    ├── run_holdout_baselines.py          # Leveled baselines (Plain LLM, ReAct Coding Agent, Shared-Principle Agent, CoverUp, TestWeaver)
    ├── run_phase3_baselines.py           # Formative study baseline runner & LLM client
    ├── sandbox_runner.py                 # Isolated subprocess sandbox (3x rerun discipline + line/branch coverage + diagnostics)
    ├── quantum_mutator.py                # Zero-in-place-edit Classical + Quantum AST mutation engine (sys.meta_path overlay)
    ├── build_module_benchmark.py         # Deterministic 3-track benchmark builder (Track M / Track C / Track B)
    ├── build_holdout_freeze.py           # Zero-overlap holdout split (20 Quantum + 10 Classical) & shared mutant pool generator
    ├── audit_cleanroom_freeze.py         # 11-check pre-flight integrity & SHA-256 freeze auditor
    ├── evaluate_suite.py                 # Standalone offline evaluator for any generated pytest suite
    ├── verify_sandbox_e2e.py             # End-to-end 5-scenario sandbox verification suite
    ├── BENCHMARK_AND_SANDBOX_SPEC.md     # Detailed benchmark and sandbox protocol specification
    ├── track_m_quantum_modules_60.csv    # Track M: 60 stratified Qiskit/QuTiP core modules
    ├── track_c_classical_control_30.csv  # Track C: 30 matched pure-Python control modules
    ├── track_b_real_bugs_unified.csv     # Track B: Real historical quantum bug registry
    ├── benchmark_manifest_hashes.json    # Deterministic SHA-256 hashes of benchmark manifests
    ├── .env.example                      # Template for OpenAI-compatible LLM API credentials
    └── cleanroom_holdout_v1/
        ├── holdout_20q_10c_manifest.json # Frozen 20 Quantum + 10 Classical unseen holdout split
        └── experiment_freeze_manifest.json # Immutable SHA-256 freeze record & 11/11 pre-flight audit checks
```

---

## Quickstart

### 1. Environment Setup

Create isolated virtual environments for target quantum frameworks (e.g., Qiskit and QuTiP) and install dependencies:

```bash
pip install -r requirements.txt
```

Copy the environment template and configure your OpenAI-compatible endpoint:

```bash
cp quantum_testgen_bench/.env.example quantum_testgen_bench/.env
# Edit quantum_testgen_bench/.env with your OPENAI_BASE_URL and OPENAI_API_KEY
```

### 2. Verify Sandbox & Freeze Integrity

```bash
python quantum_testgen_bench/verify_sandbox_e2e.py
python quantum_testgen_bench/audit_cleanroom_freeze.py
```

### 3. Run QuProbe and Leveled Baselines

```bash
# Run QuProbe (full or ablation: no_A | naive_repr | no_B | no_C | no_D)
python quantum_testgen_bench/run_L4_qtestweaver.py \
  --only-domain QUANTUM \
  --ablation full \
  --budget 15 \
  --with-mutation

# Run leveled baselines under identical budget and shared frozen mutant pool
python quantum_testgen_bench/run_holdout_baselines.py \
  --only-domain QUANTUM \
  --methods L1_plain_llm,L2_coding_agent,L2_qprompt,L3a_coverup,L3b_testweaver \
  --budget 15 \
  --with-mutation
```

---

## License

This project is released under the [MIT License](./LICENSE).
