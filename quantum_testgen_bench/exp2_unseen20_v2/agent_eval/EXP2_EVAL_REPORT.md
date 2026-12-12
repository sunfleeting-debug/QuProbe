# Experiment 2 — Hard-Tier Quantum Evaluation Report (`DeepSeek`)

- **Generated**: `2026-12-12T14:24:48` | **Modules**: `20` | **Status**: complete (0 missing or invalid pairs)
- **Frozen Mutant Pool**: `400` total (`114` `QTM_*` quantum + `286` `CLS_*` classical), generated with Bug #2-fixed `quantum_mutator.py`
- **Grading Protocol**: Bug #1 v2 expression-line conditional coverage (`raw_executed_lines` + AST span), 3x isolated rerun (`Suite 3/3`), Passing-Only (`PO-*`), AND Independent Semantic-Equivalence False-Positive Rate (`Equiv-FP%` with disjoint angles `0.91` / `0.77,-1.11` + unseen `EQ_CIRCUIT_TRANSPILE_REWRITE`).

## Table 1: Overall Main Results (RQ1 & RQ2 Ablation Ladder)

| Method | n | Suite 3/3 | PO-LCov / BCov | **PO-Mut Micro (Macro)** | **PO-QMut Micro (Macro)** | **PO-Cond (Cond-QTM)** | All-EqFP | P3-EqFP | Unseen Transpile-FP | Avg Tok (P3 Tok) | Diag(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B5_swe_agent` | 20 | 50.0% | 78.7% / 72.9% | **57.0%** (228/400; macro 57.0%) | **45.6%** (52/114; macro 45.7%) | 69.0% (57.1%) | 11/131 (8.4%) | N/A | 0/40 (0.0%) | 466.4k | 0.0s |

## Table 3: Within-Quantum `CLS` vs `QTM_*` Gap Closing

| Method | Pooled `CLS` Kill | Pooled `QTM_*` Kill | **Within-Quantum Gap (`CLS − QTM`)** |
| :--- | :---: | :---: | :---: |
| `B5_swe_agent` | 176/286 (61.5%) | 52/114 (45.6%) | **+15.9pp** |

## Table 4: Per-Quantum-Operator Kill Breakdown

| Method | `QTM_CONJ_DAG_DROP` | `QTM_GATE_SWAP` | `QTM_PHASE_SIGN_FLIP` | `QTM_QUBIT_ARG_SWAP` |
| :--- | :---: | :---: | :---: | :---: |
| `B5_swe_agent` | 10/37 (27.0%) | 12/25 (48.0%) | 28/48 (58.3%) | 2/4 (50.0%) |

## Table 5: Documented-Contract Equivalence Breakdown (`FP/Checks (TrigMods)` + Separate `CONTRACT_UNCERTAIN`)

| Method | Gauge-Free State (`0.91`) | Degenerate Eigenspace `U(m)` | Circuit Phase (`0.91`) | Kraus Mix (`0.77,-1.11`) | **Unseen Transpile Rewrite** | `CONTRACT_UNCERTAIN` *(Disputed, Non-FP)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B5_swe_agent` | 0/0 (m=0) | 0/0 (m=0) | 11/91 (12.1%, m=3) | 0/0 (m=0) | 0/40 (0.0%, m=1) | 1/16 (m=2) |

## Table 6: Equivalent-Mutant Sensitivity Analysis

- Clean non-flagged `QTM_*` (excluding `HERMITIAN_CONTRACT_REVIEW`/`SUB_EPSILON_REVIEW`): **`113/114`** | Provably-killable union `QTM_*` (`>=1` method killed): **`52/114`**

| Method | Full `QTM_*` | Clean Non-Flagged `QTM_*` | Provably-Killable Union `QTM_*` |
| :--- | :---: | :---: | :---: |
| `B5_swe_agent` | 52/114 (45.6%) | 52/113 (46.0%) | 52/52 (100.0%) |

## Table 7: Per-Framework Breakdown (`PO-Mut / PO-QMut`)

| Method | pennylane | qutip | qiskit | cirq |
| :--- | :---: | :---: | :---: | :---: |
| `B5_swe_agent` | 54.0% / 48.1% (5) | 43.0% / 20.7% (5) | 44.0% / 36.0% (5) | 87.0% / 78.0% (5) |

## Reproducibility Bundle (0-API Offline Verification)

- Rebuild command: `python quantum_testgen_bench/run_exp2_eval.py --report-only --out-dir <DIR>`

