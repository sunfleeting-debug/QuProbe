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

## Sealed Experiment 1 Archive (Motivation Study)

The sealed Experiment 1 dataset, runner scripts, 240 merged baseline records (10 SOTA baselines × 12 Quantum vs 12 Classical Python modules, 480 frozen AST mutants including 98 `QTM_*`), 0-API conditional-coverage v2 overlay, provenance manifests, and audit receipts are archived under:

- `quantum_testgen_bench/exp1_motivation_v3/` — Frozen benchmark manifest (`exp1_manifest.json`), 480 frozen mutants (`exp1_frozen_mutants.json`), and carryover baseline runs (`runs_deepseek/`).
- `quantum_testgen_bench/exp1_motivation_v3_faithful/` — Final merged report ([EXP1_MOTIVATION_V3_FAITHFUL_REPORT.md](quantum_testgen_bench/exp1_motivation_v3_faithful/EXP1_MOTIVATION_V3_FAITHFUL_REPORT.md)), sealed errata ([EXP1_SEALED_ERRATA.md](quantum_testgen_bench/exp1_motivation_v3_faithful/EXP1_SEALED_ERRATA.md)), conditional-coverage overlay (`EXP1_COND_COVERAGE_V2_OVERLAY.json`), provenance manifest (`RUN_PROVENANCE_MANIFEST.json`/`.csv`), environment lock (`ENV_LOCK_SUMMARY.json`), SHA-256 receipts (`PRE_RUN_FREEZE_SHA256.json`, `POST_RUN_FINAL_SHA256.json`), and patched/upgraded baseline runs (`runs_deepseek/`).

**Audited Main Finding**: Across the 12 quantum modules and the complete frozen mutant pool (passing-only scoring, pooled across modules), all 10 baselines achieve lower mutation scores on quantum-specific mutants (`QTM_*`) than on classical mutants (`CLS`) within the exact same modules, with pooled gaps ranging from **11.3 to 35.2 percentage points**. On the raw-suite union subset of mutants killed by at least 1 of the 10 baselines, **8/10 baselines** preserve the same direction (see `EXP1_SEALED_ERRATA.md` for exact full-precision counts and interpretation boundaries).

### Offline Table Rebuild & SHA-256 Verification (0-API)

```bash
# 1. Verify all 13 sealed files against POST_RUN_FINAL_SHA256.json
python -c "import hashlib, json; from pathlib import Path; r=Path('quantum_testgen_bench'); m={'exp1_manifest.json':'exp1_motivation_v3/exp1_manifest.json','exp1_frozen_mutants.json':'exp1_motivation_v3/exp1_frozen_mutants.json','RUN_PROVENANCE_MANIFEST.json':'exp1_motivation_v3_faithful/RUN_PROVENANCE_MANIFEST.json','EXP1_COND_COVERAGE_V2_OVERLAY.json':'exp1_motivation_v3_faithful/EXP1_COND_COVERAGE_V2_OVERLAY.json'}; d=json.loads((r/'exp1_motivation_v3_faithful/POST_RUN_FINAL_SHA256.json').read_text())['files']; res={k:(hashlib.sha256((r/m.get(k,k)).read_bytes()).hexdigest()==v) for k,v in d.items()}; print(f'{sum(res.values())}/{len(res)} SHA-256 matched'); assert all(res.values())"

# 2. Rebuild Experiment 1 report & statistics offline into a clean temporary directory
python quantum_testgen_bench/run_exp1_v3_faithful_patch.py \
  --report-only \
  --frozen-dir quantum_testgen_bench/exp1_motivation_v3 \
  --faithful-runs-dir quantum_testgen_bench/exp1_motivation_v3_faithful/runs_deepseek \
  --overlay-path quantum_testgen_bench/exp1_motivation_v3_faithful/EXP1_COND_COVERAGE_V2_OVERLAY.json \
  --out-dir ./tmp_exp1_verify
```

---

## Sealed Experiment 2 Archive (Unseen-20 — Full 23-Arm DeepSeek Master + 3-Seed Stability + 9-Arm `Qwen` + 7-Profile / 5-Family `cross_model_v1`)

The sealed Experiment 2 (`Unseen-20`) dataset, frozen mutants (`20` 100%-unseen pure-quantum modules across **Qiskit, QuTiP, PennyLane, and Cirq**, `400` frozen AST mutants including `114` `QTM_*`), **Full 23-Arm `DeepSeek` Evaluation** (6-arm causal ladder `120/120` + single-variable pure-feedback ablation `20/20` + 4 top-venue SOTA baselines `80/80` + 4 Frontier Docker Coding Agents `80/80` + 2 relaxed `200`-turn/`1800s` Agents `40/40` + budget-matched `B6_BudgetMatched` `20/20` + **ALL 4/4 cross-Agent `Q-SemCov + EqGate` plug-ins `B6+Q / B7_200t+Q / B8+Q / B5_200t+Q` `80/80`** + RQ4 single-variable plug-in ablation `B8_plus_NoObs` `20/20` — `460` runs), **3-Seed Stability** (`seed=42/101/202`, `80` new runs), **RQ5 Full-Stack Cross-Model `Qwen`** (`4` causal arms + `NoObs` ablation + `4` top-venue SOTA = **`180` runs** on independent `Qwen` `vllm-0.36.0rc1`), AND **RQ5 Extension `cross_model_v1`** (**7 configurations across 5 independent model families**: `Claude Sonnet 5`, `GLM-5.3`, `GPT-6 Luna/Sol/Astra`, `DeepSeek-1214`, `Qwen4-35B-A3B` × `4` arms × `12` purposive modules = **`336` runs**, strictly separated from the Oct-17 cohort) — plus **`Real-Bugs-46` (`276` runs including external SOTA `B2_coverup` + `B10_ach`)** and **Exp 1 (`240` runs)** totaling **1,572 sealed formal runs across 23 SHA-256 receipts** — are archived under:

- `docs/QSemCov_完整实验设计与结果技术报告.md` — Complete 1,572-run technical report (all 6 empirical blocks, 23 SHA-256 receipts).
- `quantum_testgen_bench/exp2_unseen20_v2/` — Frozen benchmark manifest (`exp2_manifest.json`), 400 frozen mutants (`exp2_frozen_mutants.json`), 6-arm causal ladder report ([EXP2_EVAL_REPORT.md](quantum_testgen_bench/exp2_unseen20_v2/EXP2_EVAL_REPORT.md)), 11-arm summary ([UNSEEN20_11ARM_MASTER_SUMMARY.md](quantum_testgen_bench/exp2_unseen20_v2/UNSEEN20_11ARM_MASTER_SUMMARY.md)), 15-arm master summary ([UNSEEN20_15ARM_MASTER_SUMMARY.md](quantum_testgen_bench/exp2_unseen20_v2/UNSEEN20_15ARM_MASTER_SUMMARY.md) / `.json`), provenance manifests, SHA-256 receipts, and post-hoc Q-SemCov audit (`posthoc_qsemcov_audit/posthoc_6arm_qsemcov_audit.json`).
- `quantum_testgen_bench/exp2_unseen20_v2/ablation_pure_feedback/` — Single-variable pure-feedback ablation (`QSemCov_NoObs_SameBudget`, `20/20`, `POST_RUN_FINAL_SHA256.json`).
- `quantum_testgen_bench/exp2_unseen20_v2/sota_eval/` — 4 top-venue SOTA baselines (`B2_coverup`, `B3_testweaver`, `B9_advertest`, `B10_ach`, `80/80`, `SOTA_POST_RUN_SHA256.json`, `SOTA_FULL20_FAIR_AUDIT.json`, `sota_and_ablation_qsemcov_posthoc.json`).
- `quantum_testgen_bench/exp2_unseen20_v2/agent_eval/` — All 4 same-model `DeepSeek` Docker Coding Agents (`B5_swe_agent` `20/20`, `B6_deepseek_harness` `20/20`, `B7_claude_code` `20/20`, `B8_codex_cli` `20/20`, `AGENT_POST_RUN_SHA256.json`, `B8_XEB_CLEAN_GRADE.json`, `agent_qsemcov_posthoc.json`).
- `quantum_testgen_bench/exp2_unseen20_v2/b6_fair_and_plugin/` — Budget-matched `B6_BudgetMatched` (`20/20`) and orthogonal plug-in `B6_plus_QSemCov` (`20/20`) ([B6_FAIR_AND_PLUGIN_REPORT.md](quantum_testgen_bench/exp2_unseen20_v2/b6_fair_and_plugin/B6_FAIR_AND_PLUGIN_REPORT.md), `B6_FAIR_AND_PLUGIN_SUMMARY.json`, `POST_RUN_FINAL_SHA256.json`).
- `quantum_testgen_bench/exp2_unseen20_v2/agent_200t_eval/` — Relaxed `200`-turn / `1800s` turn-cap alignment for `B7_claude_code_200t` (`20/20`) and `B5_swe_agent_200t` (`20/20`) ([AGENT_200T_SUMMARY.md](quantum_testgen_bench/exp2_unseen20_v2/agent_200t_eval/AGENT_200T_SUMMARY.md), `B7_ROUTE_CQC_AUDIT.json`, `POST_RUN_FINAL_SHA256.json` `125/125`).
- `quantum_testgen_bench/exp2_unseen20_v2/agent_plugins_eval/` — Cross-Agent plug-in generalization attaching identical `Q-SemCov + EqGate` (`p3_budget=4`) onto `B7_claude_code_200t`, `B8_codex_cli`, and `B5_swe_agent_200t` (`b5_200t_plugin/`, `63/63`), completing **4/4 Frontier Coding Agents** (`0/419` modeled `P3-EqFP`).
- `quantum_testgen_bench/exp2_unseen20_v2/multiseed_eval/` — 3-seed stability (`seed=42/101/202`, `80` new runs, `243/243` SHA-256 matched; `3/3` wins on 19 modules excluding Windows `map='parallel'` flakiness on `correlation`, `0/257` modeled `P3-EqFP`).
- `quantum_testgen_bench/exp2_unseen20_v2/rq5_qwen_eval/` — Full-stack RQ5 Cross-Model `Qwen` evaluation (`180` runs total: 4 causal arms `263/263` + `ablation_noobs/` `63/63` + `sota_eval/` 4 top-venue SOTA `282/282`).
- `quantum_testgen_bench/exp2_unseen20_v2/cross_model_v1/` — Supplemental 7-profile / 5-family cross-model study (`336/336 VALID_PASS`, `0` LLM errors, `20.78M` billed tokens; [CROSS_MODEL_MASTER_REPORT.md](quantum_testgen_bench/exp2_unseen20_v2/cross_model_v1/reports/CROSS_MODEL_MASTER_REPORT.md), `CROSS_MODEL_MASTER_SUMMARY.json`, `fig_cross_model_delta_matrix.{pdf,png}`, and 7 per-profile `runs/<profile>/POST_RUN_FINAL_SHA256.json` receipts totaling `1,203` sealed files; all `*.local.toml` excluded).
- `quantum_testgen_bench/real_bugs_eval_v1/sota_eval/` — External top-venue SOTA baselines on `Real-Bugs-46` (`B2_coverup` `13/46` at `492.5k` tok + `B10_ach` Meta ACH `20/46` with `35.5% All-EqFP` vs `QSemCov_Full` `18–19/46` with `9.35% All-EqFP` / `0.91% P3-EqFP`, `187/187` SHA-256 matched).

**Audited Main Findings (`Unseen-20`, Unified `DeepSeek` Backbone)**:
- **`QSemCov_Full` (Standalone Lightweight)** achieves **91.9% PO-LCov / 84.4% PO-BCov**, **73.5% PO-Mut (294/400)**, **79.8% PO-QMut (91/114)**, **`Q-SemCov = 74.2%`**, and **0.45% P3-EqFP (1/223; 0/132 modeled)** at only **113.6k avg tokens/module**, outperforming all 4 SOTA baselines (Holm-20 `p <= 0.03125`), `B6_BudgetMatched` (`72/114`, McNemar `p = 0.00256`), and 3/4 unlimited/`200t` Coding Agents (`B5_200t` `54/114`, `B7_200t` `79/114`, `B8` `74/114` at `15×–29×` tokens).
- **Cross-Agent Plug-in Generalization (`dsh` + `Claude Code 200t` + `Codex CLI`)**: Attaching the exact same 4-call `Q-SemCov + EqGate` plug-in at only **`+1.4%`–`+2.9%`** extra tokens boosts **all three** frontier Coding Agents, flips `CLS − QTM` from positive to negative on all three, and holds **`0/326 (0.00%)`** `P3-EqFP` across all modeled contracts:
  - **`B6_plus_QSemCov` (#1 across all 21 arms)**: `353 → 362/400` Mut (`9:0, p = 0.0039`), `99 → 105/114 (92.1%)` QTM (`6:0, p = 0.03125`; `94.6%` of 21-arm killable union `111/114`), `All-EqFP 24.9% → 16.1%`, `+2.9%` tokens.
  - **`B8_plus_QSemCov`**: `304 → 335/400` Mut (`31:0, p = 9.31e-10`), `74 → 96/114 (84.2%)` QTM (`8W/12T/0L`, Wilcoxon `p = 0.0078`, McNemar `22:0, p = 4.77e-07`; strict non-empty `19/19` subset: `7W/12T/0L` across all 4 frameworks, Wilcoxon `p = 0.0156`, McNemar `13:0, p = 0.000244`), `P3-EqFP = 0/224 (0.00%)`, `+1.4%` tokens.
  - **`B7_200t_plus_QSemCov`**: `296 → 328/400` Mut (`52:20, p = 0.000208`), `79 → 99/114 (86.8%)` QTM (`27:7, p = 0.000821`), `P3-EqFP = 0/100 (0.00%)`, `+2.8%` tokens (retaining one strict-3× flaky multiprocessing regression on `qutip.solver.correlation`).
- **Causal Ablations**: Against identical-gate control **`FixedContract_EqGate`** (70.2%) and single-variable observer-off ablation **`QSemCov_NoObs_SameBudget`** (70.2%, `112.0k` tokens), enabling white-box `Q-SemCov` lifts `Q-SemCov` from `60.9%` to **`74.2%`** and `PO-QMut` by **+9.6pp micro** (McNemar `14:3, p = 0.0127`). Against **`QSemCov_no_EqGate`**, enabling `EqGate` cuts `P3-EqFP` by **25×** (`11.4%` → **`0.45%`**) with zero loss in quantum mutation killing (`90/114` → `91/114`).
- **RQ5 Cross-Model Generalization (Full-Stack `Qwen` + 7-Profile / 5-Family `cross_model_v1`)**: On `Unseen-20`, switching solely to independent `Qwen` reproduces the `+10.5pp` `CLS−QTM` blind spot on `BASE` (`51.8% QTM`) and yields **`9W/11T/0L`** vs `FixedContract_EqGate` (`+14.30pp` macro, **Holm-3 `p = 0.00781`**), sweeps 4/4 SOTA by `+25.8`–`+40.0pp`, and drives modeled `P3-EqFP` to **`0/78 (0.00%)`** (while honestly revealing a contract-repair Safety–Detection Trade-off on `qsd`). The strictly separated 7-profile / 5-family `cross_model_v1` supplement (`336/336 VALID_PASS`) confirms `Full > BASE` on **`7/7` profiles** (`0L` across all 84 cells), `Full > NoObs` on **`5/6` non-saturated profiles (`4/5` families)** (led by `claude-sonnet-5 +18.06pp`, raw `p = 0.031`), exposes the **Frontier Equivalence-Fragility Paradox** (`gpt-6-astra` `63.8%` and `gpt-6.1-sol` `62.2%` `BASE All-EqFP%`), and shows `EqGate` cuts modeled `P3-EqFP` to **`0.0%` on `6/7` profiles** (`149/650 [22.9%] → 6/471 [1.27%]`).

### Offline Table Rebuild & SHA-256 Verification (0-API)

```bash
# 1. Verify all sealed Experiment 2 repo files against POST_RUN_FINAL_SHA256.json
python -c "import hashlib, json; from pathlib import Path; r=Path('quantum_testgen_bench'); e=r/'exp2_unseen20_v2'; d=json.loads((e/'POST_RUN_FINAL_SHA256.json').read_text(encoding='utf-8'))['files']; check={k:v for k,v in d.items() if not k.startswith('target/') and not k.startswith('TestWeaver/') and not k.startswith('utils.codetransform') and k!='get_conditional_line.py'}; res={k:(hashlib.sha256((e/k if (e/k).exists() else r/k).read_bytes()).hexdigest()==v) for k,v in check.items()}; print(f'{sum(res.values())}/{len(res)} Exp2 SHA-256 matched'); assert all(res.values())"

# 2. Rebuild Experiment 2 6-arm report & statistical summary offline into a clean temporary directory
python quantum_testgen_bench/run_exp2_eval.py \
  --mode qsemcov_ladder \
  --report-only \
  --exp2-dir quantum_testgen_bench/exp2_unseen20_v2 \
  --runs-dir quantum_testgen_bench/exp2_unseen20_v2/runs_deepseek \
  --out-dir ./tmp_exp2_verify
```

---

## Sealed Battlefield 2A Archive (46 Real Historical Quantum Bugs)

The sealed regression-protection evaluation (`Post-Fix -> Pre-Fix Replay`, `184/184` runs across 46 real historical quantum bugs spanning **Qiskit, QuTiP, PennyLane, and Cirq**, `0` LLM errors, `184/184` `3×` pass on `fix_commit`) is archived under:

- `quantum_testgen_bench/real_bugs_demined_v1/` & `quantum_testgen_bench/quantumswe_gold_v2/` — Frozen real-bug manifests (`real_bugs_clean_manifest.json`, `quantumswe_gold_manifest.json`) and SHA-256 freeze receipts.
- `quantum_testgen_bench/real_bugs_eval_v1/` — Final report ([REAL_BUGS_EVAL_REPORT.md](quantum_testgen_bench/real_bugs_eval_v1/progress/REAL_BUGS_EVAL_REPORT.md)), statistical summary (`progress/real_bugs_statistical_summary.json`), sensitivity & blind manual audit artifacts (`REAL_BUGS_SENSITIVITY_AND_AUDIT.json`, `progress/REAL_BUGS_MANUAL_AUDIT_SHEET_BLIND.csv`), SHA-256 receipts (`PRE_RUN_FREEZE_SHA256.json`, `REAL_BUGS_POST_RUN_SHA256.json`), and all 184 sealed runs (`runs_deepseek/{BASE,FixedContract_EqGate,QSemCov_no_EqGate,QSemCov_Full}/`). *(Local upstream repo checkout caches `_snapshots/` and `snapshots/` are excluded from Git.)*

**Audited Main Finding (46 Real Historical Quantum Bugs)**:
- **`QSemCov_Full`** achieves the highest real-bug regression detection at **41.9% (`18/43` PO `3/3 P→F`)** vs `BASE` **34.1% (`15/44`)**, `FixedContract_EqGate` **36.4% (`16/44`)**, and `QSemCov_no_EqGate` **36.6% (`15/41`)**, while slashing new-test equivalence false positives (`P3-EqFP`) from **`46.1%` (`275/597`, `QSemCov_no_EqGate`)** down to **`0.9%` (`2/220`)** (**51×** reduction) and lowering full-suite `All-EqFP` to the lowest of all arms (**`9.4%`, `42/449`**).

---

## License

This project is released under the [MIT License](./LICENSE).
